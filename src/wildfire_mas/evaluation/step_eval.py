"""PtC step 3 on its own: what does every normalisation rule and check do?  (`wfmas step-eval <run folder>`)

No language model is called. A t2s-ablation run saved the model's raw plans; each is REPLAYED through grounding,
normalisation, the checks, compiling, GraphDB and the answer checks - with rules switched off one at a time or in
groups - and scored against the gold query (same result-set F1 as t2s-ablation). Queries are cached, so the many
replays cost little.

Outcome of a question in one replay: correct (answered, F1 >= 0.5) / wrong (answered, F1 < 0.5) / declined.

  remove one   full pipeline minus rule R, compared with the full pipeline  -> R's real contribution
  add one      raw plans (every switchable rule off) plus rule R            -> what R does on its own
  modes        raw / normalisation only (no checks) / full / full minus each check -> risk-coverage table

Report card per rule (remove-one; full vs without R, per question):
  fixed     wrong or declined without R  -> correct with R
  broke     correct without R            -> wrong with R
  lost      correct without R            -> declined with R      (for a check: a wrong rejection)
  stopped   wrong without R              -> declined with R      (for a check: a right rejection)
  new wrong declined without R           -> wrong with R
Decision rule (72 questions = small numbers): look at a rule only if it broke, lost or newly answered wrongly
>= 2 questions; change it only if those cases share one pattern; otherwise keep it. The final evidence still comes from a fresh test set.

Limit: the replay uses the plan the model wrote (the first attempt when the run saved it). The repair round needs
the model, so its effect is not replayed - confirm decisions with one live dev run."""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
from collections import Counter
from pathlib import Path


def outcome(answered: bool, f1: float) -> str:
    return ("correct" if f1 >= 0.5 else "wrong") if answered else "declined"


def transitions(base: dict, other: dict) -> Counter:
    """Per-question outcome change from `other` (without the rule) to `base` (with it)."""
    t = Counter()
    for q, a in base.items():
        b = other.get(q)
        if b is None or a == b:
            continue
        if a == "correct":
            t["fixed"] += 1
        elif b == "correct":
            t["broke" if a == "wrong" else "lost"] += 1
        elif b == "wrong" and a == "declined":
            t["stopped"] += 1
        elif b == "declined" and a == "wrong":
            t["new wrong"] += 1
    return t


def evaluate(settings, run_dir: Path, dataset: Path, config: str = "ptc", first_attempt: bool = True,
             log=print) -> Path:
    from ..kg import ptc_engine as pe
    from ..kg.ffonto_bridge import FfontoBridge
    from ..kg.linking import ValueIndex
    from ..kg.ptc import PlanError, compile_plan
    from ..kg.schema_graph import SchemaGraph, Shortener
    from ..kg.t2s_compact import Catalog
    from ..tools.toolkit import Toolkit
    from .ooc import display_select, raw_select

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise SystemExit("needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    config_, kgm = br.qa["config"], br.qa.get("kg")
    M = importlib.import_module("qa.metrics")
    sel = lambda q: raw_select(config_, q, 120)  # noqa: E731
    tk = Toolkit(settings)
    sg = tk.kg_schema_graph(select=sel)
    g, prefixes = SchemaGraph.from_dict(sg), sg["prefixes"]
    sh = Shortener(prefixes)
    cat = Catalog.from_dict(tk.kg_schema_catalog(select=sel, live=False))
    vidx = ValueIndex.build(sel, g, sh)
    gold_items = {x["id"]: x for x in (json.loads(ln) for ln in dataset.read_text(encoding="utf-8").splitlines() if ln.strip())}
    rows = [json.loads(x) for x in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["config"] == config and r["id"] in gold_items
            and gold_items[r["id"]].get("gold_sparql") and (r.get("plan") or r.get("attempt_plans"))]
    if not rows:
        raise SystemExit(f"no {config} rows with saved plans and a gold query in {run_dir}")
    used_first = sum(1 for r in rows if first_attempt and r.get("attempt_plans"))
    log(f"{len(rows)} questions · plans: first attempt for {used_first}, final plan for {len(rows) - used_first} "
        f"(older runs saved only the final plan)")

    cache: dict[str, dict] = {}

    def run(q: str) -> dict:
        if q not in cache:
            cache[q] = display_select(config_, kgm, q, timeout=20)
        return cache[q]

    gold_rows, ctxs, linked = {}, {}, {}
    for r in rows:
        it = gold_items[r["id"]]
        gold_rows[r["id"]] = run(it["gold_sparql"]).get("rows") or []
        ctx = {"record": it.get("record"), "date": it.get("date")}
        if ctx["record"]:
            ctx["record_class"] = asyncio.run(pe.record_class(ctx["record"], g, sh, run))
        ctxs[r["id"]] = ctx
        linked[r["id"]] = pe.link_terms(it["question"], cat, g, sh, [],
                                        seeds=[ctx["record_class"]] if ctx.get("record_class") else None,
                                        value_index=vidx)

    def replay(off: set[str]) -> dict[str, dict]:
        res = {}
        with pe.rules_off(off):
            for r in rows:
                q = gold_items[r["id"]]["question"]
                raw = (r.get("attempt_plans") or [None])[0] if first_attempt and r.get("attempt_plans") \
                    else r.get("plan")
                ctx = ctxs[r["id"]]
                answered, f1, would = False, 0.0, None
                try:
                    plan, _, probs = pe.prepare_plan(copy.deepcopy(raw or {}), q, ctx, linked[r["id"]], g, sh, cat,
                                                     vidx)
                    cands = compile_plan(plan, g, prefixes, k=3, context=ctx)
                    if probs:
                        rows1 = run(cands[0].sparql).get("rows") or [] if cands else []
                        would = M.result_set_prf(rows1, gold_rows[r["id"]])[2]
                    else:
                        for i, c in enumerate(cands, 1):
                            out = run(c.sparql)
                            cp = asyncio.run(pe.check_answer(plan, c, out, ctx, g, prefixes, run, 3, i))
                            got = [{k: v for k, v in x.items() if not k.startswith("_n_")}
                                   for x in out.get("rows") or []]
                            if not cp:
                                answered, f1 = True, M.result_set_prf(got, gold_rows[r["id"]])[2]
                                break
                            if i == 1:
                                would = M.result_set_prf(got, gold_rows[r["id"]])[2]
                except (PlanError, KeyError, TypeError, ValueError):
                    pass
                res[r["id"]] = {"outcome": outcome(answered, f1), "F1": f1 if answered else 0.0, "would": would}
        return res

    switchable = [n for n, (kind, _) in pe.RULES.items() if kind != "prompt"]
    norm_rules = [n for n in switchable if pe.RULES[n][0] == "norm"]
    check_rules = [n for n in switchable if pe.RULES[n][0] in ("check", "contract")]
    log(f"replaying: full, raw, normalisation only, {len(switchable)} remove-one, {len(norm_rules)} add-one ...")
    full = replay(set())
    raw_ = replay(set(switchable))
    norm_only = replay(set(check_rules))
    remove = {n: replay({n}) for n in switchable}
    add = {n: replay(set(switchable) - {n}) for n in norm_rules}

    fam = {r["id"]: gold_items[r["id"]].get("family") or "?" for r in rows}
    oc = lambda d: {q: v["outcome"] for q, v in d.items()}  # noqa: E731
    n = len(rows)

    def rate(d):
        c = Counter(v["outcome"] for v in d.values())
        f1 = sum(v["F1"] for v in d.values()) / n
        return (f"{(c['correct'] + c['wrong']) / n:.2f} | {c['correct'] / n:.2f} | {c['wrong'] / n:.2f} | "
                f"{c['declined'] / n:.2f} | {f1:.3f}")

    L = [f"# Normalise-and-check step on its own: {run_dir.name} · {config}", "",
         f"{n} questions · plans replayed (no model calls) · {len(cache)} distinct queries", "",
         "## Risk and coverage", "",
         "| setting | answered | correct | wrong | declined | result F1 |", "|---|---|---|---|---|---|",
         f"| raw plans (no normalisation, no checks) | {rate(raw_)} |",
         f"| normalisation only (no checks) | {rate(norm_only)} |",
         f"| **full step** | {rate(full)} |"]
    for c in check_rules:
        L.append(f"| full minus {c} | {rate(remove[c])} |")
    L += ["", "## Report card per rule (remove one: full pipeline vs full without the rule)", "",
          "| rule | what it does | changes | fixed | broke | lost | stopped | new wrong | families (+fixed / -broke,lost) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r_ in switchable:
        t = transitions(oc(full), oc(remove[r_]))
        changed = sum(1 for q in full if full[q]["outcome"] != remove[r_][q]["outcome"])
        fams = Counter()
        for q in full:
            a, b = full[q]["outcome"], remove[r_][q]["outcome"]
            if a == "correct" and b != "correct":
                fams[fam[q]] += 1
            elif b == "correct" and a != "correct":
                fams[fam[q]] -= 1
        fs = ", ".join(f"{k} {v:+d}" for k, v in sorted(fams.items(), key=lambda x: -abs(x[1])) if v)
        flag = " **check**" if t["broke"] + t["lost"] + t["new wrong"] >= 2 else ""
        L.append(f"| {r_}{flag} | {pe.RULES[r_][1]} | {changed} | {t['fixed']} | {t['broke']} | {t['lost']} | "
                 f"{t['stopped']} | {t['new wrong']} | {fs or '-'} |")
    L += ["", "## Each normalisation rule on its own (add one: raw plans + the rule)", "",
          "| rule | fixed | broke | lost | stopped | new wrong |", "|---|---|---|---|---|---|"]
    for r_ in norm_rules:
        t = transitions(oc(add[r_]), oc(raw_))
        L.append(f"| {r_} | {t['fixed']} | {t['broke']} | {t['lost']} | {t['stopped']} | {t['new wrong']} |")
    wrong_rej = [(q, full[q]) for q in full if full[q]["outcome"] == "declined" and (full[q]["would"] or 0) >= 0.5]
    L += ["", f"## Declined although the query would have been right: {len(wrong_rej)}", ""]
    for q, v in wrong_rej[:15]:
        L.append(f"- {q} ({fam[q]}): would have scored F1 {v['would']:.2f} - {gold_items[q]['question']}")
    L += ["", "Rules marked **check** broke, lost or newly answered wrongly at least 2 questions: look at those cases before changing "
              "anything; a rule is narrowed only if its losses share one pattern."]
    out = run_dir / f"step_eval_{config}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    (run_dir / f"step_eval_{config}.json").write_text(json.dumps(
        {"full": full, "raw": raw_, "norm_only": norm_only, "remove": remove, "add": add}, indent=1), encoding="utf-8")
    log("\n".join(L[:40]))
    log(f"-> {out}")
    return out
