"""PtC step 1 on its own: does "link schema terms" offer what the gold query needs?  (`wfmas link-eval`)

No language model is called. For every question with a gold SPARQL query (the out-of-catalogue DEV set by default -
never the test set, which must stay unseen while the linker is changed):

  terms   the classes, properties and concepts the gold query uses (skos/rdf/rdfs plumbing and record IRIs
          excluded), compared with what link_terms offers the planner:
            linked        offered with the normal limits (80 properties, 10 concepts, prompt budget aside)
            cut by cap    found, but only when the limits are lifted (the limit is the cause)
            not reached   not found even without limits (the matching / expansion is the cause)
  values  the literal names and codes the gold query filters on (site names, event codes, ...):
            verbatim      the stored value appears in the question as written (all that version 1 can use)
            linked        version 2's value linking offers the stored value

Both versions are measured on the same questions: v1 = word matching only (the frozen version 1),
v2 = + concept linking by meaning (embeddings, merged by rank fusion) + value linking (kg/linking.py).

The result is the baseline for every change to the linking step: re-run after each change and compare."""
from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

SKIP_PREFIXES = ("skos:", "rdf:", "rdfs:", "xsd:", "owl:")
TERM_RE = re.compile(r"(?<![\w<])((?:ffonto|ffontov|ffo|ffv|sosa|prov|skos|rdf|rdfs):[A-Za-z_][\w-]*)")
STR_EQ = re.compile(r'STR\(\?(\w+)\)\s*=\s*"([^"]+)"')


def gold_terms(sparql: str, sh) -> list[str]:
    body = "\n".join(x for x in sparql.splitlines() if not x.strip().upper().startswith("PREFIX"))
    found = [(m.start(), m.group(1)) for m in TERM_RE.finditer(body)]
    for m in re.finditer(r"<(https?://[^>\s]+)>", body):         # concepts written as full IRIs
        short = sh(m.group(1)) or ""
        if short.startswith(("ffonto:", "ffontov:")):
            found.append((m.start(), short))
    out = []
    for _, t in sorted(found):
        c = sh.canon(t)
        if not c.startswith(SKIP_PREFIXES) and c not in out:
            out.append(c)
    return out


def gold_values(sparql: str, sh) -> list[dict]:
    """[{attribute, value}] for every FILTER(STR(?v) = "...") - the attribute is the last property before ?v."""
    body = "\n".join(x for x in sparql.splitlines() if not x.strip().upper().startswith("PREFIX"))
    out = []
    for var, val in STR_EQ.findall(body):
        m = re.findall(r"([\w:]+)\s+\?" + var + r"\b", body)
        prop = sh.canon(m[-1].split("/")[-1]) if m else None
        out.append({"attribute": prop, "value": val})
    return out


def kind_of(t: str, g) -> str:
    if t in g.classes:
        return "class"
    if t in g.attrs or g.is_object(t):
        return "property"
    return "concept"


def evaluate(settings, dataset: Path, out_dir: Path | None = None, k: int = 8, hints: int = 3, log=print,
             embed_model: str | None = None, min_sim: float | None = None) -> Path:
    from ..kg.ffonto_bridge import FfontoBridge
    from ..kg.linking import ConceptIndex, ValueIndex, ollama_embedder
    from ..kg.ptc_engine import link_terms, record_class
    from ..kg.schema_graph import SchemaGraph, Shortener
    from ..kg.t2s_compact import Catalog
    from ..tools.toolkit import Toolkit
    from .ooc import raw_select

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise SystemExit("needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    config, cqs = br.qa["config"], br.qa["cqs"]
    items = [json.loads(x) for x in dataset.read_text(encoding="utf-8").splitlines() if x.strip()]
    items = [i for i in items if i.get("gold_sparql")]
    if not items:
        raise SystemExit(f"{dataset}: no question with a gold_sparql (use an out-of-catalogue dataset)")
    if "test" in dataset.name.lower():
        log("note: this looks like a TEST set - measure linker changes on the dev set only")
    sel = lambda q: raw_select(config, q, 120)  # noqa: E731
    tk = Toolkit(settings)
    sg = tk.kg_schema_graph(select=sel)
    g, prefixes = SchemaGraph.from_dict(sg), sg["prefixes"]
    sh = Shortener(prefixes)
    cat = Catalog.from_dict(tk.kg_schema_catalog(select=sel, live=False))
    em = embed_model or getattr(config, "EMBED_MODEL", "bge-m3")
    log(f"version 2 indexes: concepts embedded with {em}, stored names read from GraphDB ...")
    cidx = ConceptIndex.build(cat, sh, ollama_embedder(config.OLLAMA_URL, em))
    if min_sim is not None:
        cidx.min_sim = min_sim
    vidx = ValueIndex.build(sel, g, sh)
    log(f"  {len(cidx.ids)} concepts · names: " + ", ".join(f"{a} {len(v)}" for a, v in vidx.values.items()))
    pool = settings.path("eval/datasets/golden_partA.jsonl")
    allowed = {json.loads(x)["question"].strip().lower() for x in Path(pool).read_text(encoding="utf-8").splitlines()
               if x.strip() and json.loads(x).get("split") == "dev"}

    def run(q):
        try:
            return {"ok": True, "rows": sel(q)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "rows": [], "errors": [str(e)]}

    rows, tally = [], Counter()
    for it in items:
        near = br.nearest_examples(it["question"], k=k, exclude_self=True, allowed=allowed) or []
        hs = list(dict.fromkeys(e["label"] for e in near if e.get("label") in cqs.REGISTRY))[:hints]
        rc = asyncio.run(record_class(it["record"], g, sh, run)) if it.get("record") else None
        seeds = [rc] if rc else None
        versions = {"v1": {}, "v2": {"concept_index": cidx, "value_index": vidx}}
        row = {"id": it["id"], "family": it.get("family"), "question": it["question"]}
        for ver, extra in versions.items():
            normal = link_terms(it["question"], cat, g, sh, hs, seeds=seeds, **extra)
            wide = link_terms(it["question"], cat, g, sh, hs, max_props=10 ** 5, max_concepts=10 ** 5, seeds=seeds,
                              **extra)
            offered = set(normal["classes"]) | set(normal["props"]) | set(normal["concepts"])
            wide_set = set(wide["classes"]) | set(wide["props"]) | set(wide["concepts"])
            terms = []
            for t in gold_terms(it["gold_sparql"], sh):
                status = "linked" if t in offered else "cut by cap" if t in wide_set else "not reached"
                terms.append({"term": t, "kind": kind_of(t, g), "status": status})
                tally[(ver, kind_of(t, g), status)] += 1
            linked_vals = {(v["attribute"], v["value"].strip().lower()) for v in normal.get("values") or []}
            vals = []
            for v in gold_values(it["gold_sparql"], sh):
                ok = v["value"].strip().lower() in it["question"].lower() if ver == "v1" else \
                    (v["attribute"], v["value"].strip().lower()) in linked_vals
                vals.append({**v, "usable": ok})
                tally[(ver, "value", "usable" if ok else "not usable")] += 1
            if ver == "v2":                         # meaning similarity of every gold concept (for the threshold)
                for t in terms:
                    if t["kind"] == "concept":
                        r_ = cidx.rank_of(it["question"], t["term"])
                        if r_:
                            t["sim"], t["sim_rank"] = round(r_[0], 3), r_[1]
                sc = cidx.scores(it["question"])
                row["sims_top8"] = sorted((float(x) for x in sc), reverse=True)[:8] if sc is not None else []
            row[ver] = {"terms": terms, "values": vals, "offered_values": normal.get("values") or [],
                        "concepts": normal["concepts"], "all_terms_linked": all(t["status"] == "linked" for t in terms),
                        "all_values_usable": all(v["usable"] for v in vals)}
        rows.append(row)

    out_dir = out_dir or settings.root / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_link_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                         encoding="utf-8")
    n = len(rows)
    both = lambda f: " → ".join(f"{sum(f(r[v]) for r in rows)}/{n}" for v in ("v1", "v2"))  # noqa: E731
    L = [f"# Linking step on its own: {dataset.name}", "",
         f"{n} questions · no language model · hints from the Part A dev split (k={k}, {hints} hints) · "
         f"limits: 80 properties, 10 concepts · v1 = word matching (frozen) · v2 = + meaning + stored names", "",
         f"- **every gold term offered (v1 → v2): {both(lambda x: x['all_terms_linked'])}**",
         f"- every gold name/code usable (v1 → v2): {both(lambda x: x['all_values_usable'])} "
         f"(questions without names count as usable)",
         f"- **both (the planner has everything it needs): "
         f"{both(lambda x: x['all_terms_linked'] and x['all_values_usable'])}**",
         f"- questions that filter on a stored name or code: {sum(bool(r['v1']['values']) for r in rows)}", "",
         "| gold term kind | v1 linked | v1 recall | v2 linked | v2 cut by cap | v2 not reached | v2 recall |",
         "|---|---|---|---|---|---|---|"]
    for kind in ("class", "property", "concept", "value"):
        if kind == "value":
            a1, b1 = tally[("v1", "value", "usable")], tally[("v1", "value", "not usable")]
            a2, b2 = tally[("v2", "value", "usable")], tally[("v2", "value", "not usable")]
            if a1 + b1:
                L.append(f"| stored name/code | {a1} | {a1 / (a1 + b1):.2f} | {a2} | - | {b2} | {a2 / (a2 + b2):.2f} |")
            continue
        c1 = [tally[("v1", kind, s_)] for s_ in ("linked", "cut by cap", "not reached")]
        c2 = [tally[("v2", kind, s_)] for s_ in ("linked", "cut by cap", "not reached")]
        if sum(c1):
            L.append(f"| {kind} | {c1[0]} | {c1[0] / sum(c1):.2f} | {c2[0]} | {c2[1]} | {c2[2]} | "
                     f"{c2[0] / sum(c2):.2f} |")
    miss = Counter((t["term"], t["status"]) for r in rows for t in r["v2"]["terms"] if t["status"] != "linked")
    if miss:
        L += ["", "Still missing in v2 (how often):", "", "| term | why | n |", "|---|---|---|"]
        L += [f"| {t} | {s_} | {c} |" for (t, s_), c in miss.most_common(25)]
    gc = [t for r in rows for t in r["v2"]["terms"] if t["kind"] == "concept" and "sim" in t]
    if gc:
        L += ["", f"Concepts by meaning (threshold now {cidx.min_sim}, top {cidx.top} per question, + parent categories):", "",
              "| gold concept | question | similarity | rank among all concepts | status |", "|---|---|---|---|---|"]
        for r in rows:
            for t in r["v2"]["terms"]:
                if t["kind"] == "concept" and "sim" in t:
                    L.append(f"| {t['term']} | {r['id']} | {t['sim']:.3f} | {t['sim_rank']} | {t['status']} |")
        L += ["", "Threshold sweep (a gold concept counts as found by meaning if similarity >= threshold and rank <= 8;"
                  " noise = concepts per question above the threshold, out of the top 8):", "",
              "| threshold | gold concepts found by meaning | mean concepts offered by meaning |", "|---|---|---|"]
        for th in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
            found = sum(1 for t in gc if t["sim"] >= th and t["sim_rank"] <= 8)
            noise = sum(sum(1 for x in r.get("sims_top8", []) if x >= th) for r in rows) / max(1, len(rows))
            L.append(f"| {th:.2f} | {found}/{len(gc)} | {noise:.1f} |")
    missed = [r for r in rows if not r["v2"]["all_terms_linked"]]
    if missed:
        L += ["", "What v2 offered where a gold term was missing:", "",
              "| id | question | missing | concepts offered |", "|---|---|---|---|"]
        for r in missed[:12]:
            ms = ", ".join(t["term"] for t in r["v2"]["terms"] if t["status"] != "linked")
            L.append(f"| {r['id']} | {r['question']} | {ms} | {', '.join(r['v2']['concepts'][:10])} |")
    bad = [(r, v) for r in rows for v in r["v2"]["values"] if not v["usable"]]
    if bad:
        L += ["", "Stored names v2 did not link:", "", "| id | stored value | offered instead | question |",
              "|---|---|---|---|"]
        for r, v in bad[:15]:
            off = "; ".join(x["value"] for x in r["v2"]["offered_values"][:2]) or "-"
            L.append(f"| {r['id']} | `{v['value']}` | {off} | {r['question']} |")
    noise = [r for r in rows if r["v2"]["offered_values"] and not r["v1"]["values"]]
    L += ["", f"Questions without a name in the gold query that were still offered stored names (noise): "
              f"{len(noise)}/{n}" + ("".join(f"\n- {r['id']}: {r['question']} → "
                                            f"{', '.join(x['value'] for x in r['v2']['offered_values'][:2])}"
                                            for r in noise[:8]))]
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L))
    log(f"results in {out_dir}")
    return out_dir
