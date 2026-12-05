"""PtC stage-1 validation (`wfmas ptc-roundtrip`): can path search + compiler rebuild the tested CQs?

For every core CQ with a plan in eval/ptc_roundtrip.yaml:
  1. compile the plan into k candidate queries (schema graph + path search + compiler; no LLM),
  2. run each candidate and the ORIGINAL tested query on the same GraphDB repository (read-only),
  3. compare the DISTINCT rows on the mapped columns (plan label -> original column): precision, recall, F1, exact.

Reported per CQ: rank-1 candidate (cheapest path) and the execution-selected candidate (first one that returns rows,
as stage 2 will select). CQs outside the PtC fragment are listed with the reason. Nothing is written to the graph."""
from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import yaml

from ..kg.ptc import Plan, PlanError, compile_plan
from ..kg.schema_graph import build_from_store


def _norm(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return f"{float(v):.6g}"
    s = str(v).strip()
    try:
        return f"{float(s):.6g}" if s and s.lstrip("-").replace(".", "", 1).isdigit() else s
    except ValueError:
        return s


def row_set(rows: list[dict], cols: list[str]) -> set[tuple]:
    return {tuple(_norm(r.get(c)) for c in cols) for r in rows}


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def cells(rows: list[dict]) -> set[str]:
    """Non-identifier values of ALL columns, normalised like ffonto-v2's result-set metric (qa/metrics._cells)."""
    import string

    out = set()
    for r in rows:
        for k, v in r.items():
            if str(k).startswith("_n_"):
                continue
            v = str(v if v is not None else "").strip()
            if not v or v.startswith(("http", "urn:", "ffd:")):
                continue
            t = "".join(ch if ch not in string.punctuation else " " for ch in v.lower())
            out.add(" ".join(w for w in t.split() if w not in ("a", "an", "the")))
    return out


def prefixes_for(settings, tk) -> dict[str, str]:
    px = {"ffonto": settings.get("ontology.base", "http://purl.org/ffonto#"),
          "ffontov": settings.get("ontology.vocab", "http://purl.org/ffonto/vocab#")}
    try:
        for p, ns in dict(tk.guard.default_prefixes).items():
            px.setdefault(p, ns)
    except Exception:  # noqa: BLE001
        pass
    return px


def roundtrip(settings, plans_file: Path, k: int = 3, with_data: bool = True, lam: float | None = None,
              only: list[str] | None = None, log=print) -> Path:
    from ..kg.ffonto_bridge import FfontoBridge
    from ..tools.toolkit import Toolkit

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise SystemExit("needs FFONTO_V2_PATH (the tested CQs) and GraphDB with your ffonto-v2 data")
    reg = br.qa["cqs"].REGISTRY
    gold_q = {cid: getattr(c, "query", None) for cid, c in reg.items()}
    tk = Toolkit(settings)
    select = tk.store.select
    px = prefixes_for(settings, tk)

    t0 = time.perf_counter()
    g = build_from_store(select, px, [q for q in gold_q.values() if q], with_data=with_data, log=log)
    if lam is not None:
        g.lam = lam
    log(f"schema graph: {g.stats()} ({time.perf_counter() - t0:.1f} s)")
    if not g.edges:
        raise SystemExit("the schema graph has no object-property edges: is the FFOnto ontology loaded in "
                         f"GraphDB repository {settings.get('graphdb.repository')}?")
    spec = yaml.safe_load(plans_file.read_text(encoding="utf-8")) or {}

    out_dir = settings.root / settings.get("paths.runs_dir", "runs") / f"{datetime.now():%Y%m%d_%H%M%S}_ptc_roundtrip"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "schema_graph.json").write_text(json.dumps(g.to_dict(), indent=1), encoding="utf-8")
    results = []
    for cid in sorted(gold_q, key=lambda x: (int("".join(ch for ch in x if ch.isdigit()) or 0), x)):
        if only and cid not in only:
            continue
        item = spec.get(cid)
        rec = {"cq": cid}
        if item is None:
            rec.update(status="no plan")
        elif "out" in item:
            rec.update(status="out of fragment", reason=item["out"])
        else:
            cols = item["columns"]                      # plan label -> original column
            labels, gcols = list(cols), [cols[x] for x in cols]
            try:
                gold_rows = select(gold_q[cid])
                gold = row_set(gold_rows, gcols)
            except Exception as e:  # noqa: BLE001
                rec.update(status="gold query failed", error=f"{e.__class__.__name__}: {str(e)[:200]}")
                results.append(rec)
                continue
            try:
                cands = compile_plan(Plan.from_dict(item["plan"]), g, px, k=k)
            except PlanError as e:
                rec.update(status="compile failed", error=str(e)[:300], gold_rows=len(gold))
                results.append(rec)
                continue
            runs = []
            for i, c in enumerate(cands, 1):
                guard_ok = tk.guard.check(c.sparql).ok
                try:
                    rows = select(c.sparql)
                    pred = row_set(rows, labels)
                    p, r, f = prf(pred, gold)
                    full = prf(cells(rows), cells(gold_rows))[2]   # all columns of the CQ, as t2s-ablation scores
                    runs.append({"rank": i, "cost": c.cost, "guard_ok": guard_ok, "rows": len(pred), "P": p, "R": r,
                                 "F1": f, "exact": pred == gold, "full_F1": full, "sparql": c.sparql,
                                 "notes": c.notes})
                except Exception as e:  # noqa: BLE001
                    runs.append({"rank": i, "cost": c.cost, "guard_ok": guard_ok, "error": str(e)[:200],
                                 "sparql": c.sparql, "rows": 0, "F1": 0.0, "exact": False})
            first = runs[0]
            selected = next((x for x in runs if x.get("rows")), first)     # execution-guided: first with rows
            oracle = max(runs, key=lambda x: (x["F1"], -x["rank"]))
            rec.update(status="compiled", gold_rows=len(gold), candidates=len(runs), runs=runs,
                       rank1_exact=first["exact"], rank1_F1=first["F1"], selected_rank=selected["rank"],
                       selected_exact=selected["exact"], selected_F1=selected["F1"],
                       full_F1=selected.get("full_F1", 0.0), oracle_rank=oracle["rank"],
                       oracle_F1=oracle["F1"], gold_sparql=gold_q[cid])
        results.append(rec)
        log(f"  {cid}: {rec['status']}" + (f" · rank-1 F1 {rec['rank1_F1']:.2f}, selected #{rec['selected_rank']} "
                                          f"F1 {rec['selected_F1']:.2f}" if rec["status"] == "compiled" else ""))

    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    # a CQ whose original query returns no rows on this repository cannot show a difference: listed, not counted
    for r in results:
        if r["status"] == "compiled" and r["gold_rows"] == 0:
            r["status"] = "no data (gold empty)"
    comp = [r for r in results if r["status"] == "compiled"]
    infrag = [r for r in results if r["status"] not in ("out of fragment", "no plan", "no data (gold empty)")]
    outs = [r for r in results if r["status"] == "out of fragment"]
    pct = lambda n, d: f"{n}/{d} ({n / d:.0%})" if d else "0/0"  # noqa: E731
    L = ["# PtC stage 1: round trip of the tested CQs", "",
         f"Schema graph: {g.stats()} · data-derived edges {'on' if with_data else 'off'} · k = {k} · "
         f"lambda = {g.lam}", "",
         f"- CQs: {len(results)} · inside the PtC fragment with data: {len(infrag)} · outside: {len(outs)} · "
         f"gold query returns no rows here: {sum(r['status'] == 'no data (gold empty)' for r in results)}",
         f"- compiled: {pct(len(comp), len(infrag))}",
         f"- **identical rows, cheapest path (rank 1): {pct(sum(r['rank1_exact'] for r in comp), len(infrag))}**",
         f"- **identical rows, execution-selected candidate: {pct(sum(r['selected_exact'] for r in comp), len(infrag))}**",
         f"- identical rows, best of k (upper bound): {pct(sum(r['oracle_F1'] == 1.0 for r in comp), len(infrag))}",
         f"- mean row F1: rank 1 {statistics.mean([r['rank1_F1'] for r in comp] or [0]):.3f} · selected "
         f"{statistics.mean([r['selected_F1'] for r in comp] or [0]):.3f}",
         f"- **full-output cell F1 (all CQ columns, the t2s-ablation measure; the ceiling for a plan-based "
         f"answer): {statistics.mean([r['full_F1'] for r in comp] or [0]):.3f}**",
         f"- every candidate passes the SPARQL guard: "
         f"{all(x.get('guard_ok') for r in comp for x in r['runs'])}", "",
         "| CQ | status | gold rows | rank-1 F1 | selected | selected F1 | full-output F1 | candidate costs |",
         "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["status"] == "compiled":
            L.append(f"| {r['cq']} | compiled | {r['gold_rows']} | {r['rank1_F1']:.2f} | #{r['selected_rank']} | "
                     f"{r['selected_F1']:.2f} | {r['full_F1']:.2f} | {', '.join(str(x['cost']) for x in r['runs'])} |")
        else:
            L.append(f"| {r['cq']} | {r['status']} | {r.get('gold_rows', '-')} | - | - | - | - | "
                     f"{r.get('reason') or r.get('error') or ''} |")
    bad = [r for r in comp if not r["selected_exact"]]
    if bad:
        L += ["", "## Not identical (check these)", ""]
        for r in bad:
            s = next(x for x in r["runs"] if x["rank"] == r["selected_rank"])
            L += [f"### {r['cq']}: selected #{s['rank']}, P {s.get('P', 0):.2f} R {s.get('R', 0):.2f}, "
                  f"{s.get('rows')} vs {r['gold_rows']} rows", "", "```sparql", s["sparql"], "```", ""]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    return out_dir
