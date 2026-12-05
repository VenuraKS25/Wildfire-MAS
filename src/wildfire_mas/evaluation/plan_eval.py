"""PtC step 2 on its own: what did the plan get wrong?  (`wfmas plan-eval <run folder>`)

No language model is called: a t2s-ablation run already saved every plan. Each plan is compared with the gold
query of its question (out-of-catalogue sets have one):

  aggregation   count / avg / max / min / sum / top-1 by a value / plain list - same as the gold?
                (max and "top-1 by the value" are accepted as the same answer)
  properties    the attributes (literal-valued properties) the gold uses - in the plan? replaced by another one?
  concepts      the concepts the gold filters on - in the plan's conditions?
  extra         conditions on attributes or concepts the gold does not have (over-constraining)
  nodes         a returned column that yields entity nodes (identifiers) instead of values

Every LOST question (result F1 < 0.5) gets its first failing check as the reason, in this order:
no valid plan -> aggregation -> wrong property -> missing property -> concept -> extra condition -> returns nodes ->
plan looks right (then the loss is in compiling, the data or the answer check, not in planning)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .link_eval import gold_terms, kind_of


def gold_agg(sparql: str) -> str:
    b = sparql.upper()
    for fn in ("COUNT", "AVG", "MAX", "MIN", "SUM"):
        if re.search(rf"\(\s*{fn}\s*\(", b):
            return fn.lower()
    if re.search(r"ORDER\s+BY\s+DESC", b) and re.search(r"LIMIT\s+1\b", b):
        return "top"
    if re.search(r"ORDER\s+BY", b) and re.search(r"LIMIT\s+1\b", b):
        return "bottom"
    return "list"


def plan_agg(plan: dict) -> str:
    for r in plan.get("return") or []:
        if r.get("agg"):
            return r["agg"]
    ob = plan.get("order_by") or []
    if ob and plan.get("limit") == 1:
        first = ob[0] if isinstance(ob[0], dict) else {"desc": False}
        return "top" if first.get("desc") else "bottom"
    return "count (no agg)" if plan.get("answer_type") == "count" else "list"


SAME = {("max", "top"), ("top", "max"), ("min", "bottom"), ("bottom", "min"), ("count", "count (no agg)")}


def plan_terms(plan: dict, sh) -> tuple[set, set, list]:
    """(attribute-like terms used, concept values used, constraints as (term, op))."""
    terms, concepts, cons = set(), set(), []
    for r in plan.get("return") or []:
        terms.add(sh.canon(str(r.get("term"))))
    for c in plan.get("constraints") or []:
        t = sh.canon(str(c.get("term")))
        terms.add(t)
        cons.append((t, c.get("op"), c.get("value")))
        for v in (c.get("value") if isinstance(c.get("value"), list) else [c.get("value")]):
            if isinstance(v, str) and ":" in v and not v.startswith(("$", "http")):
                concepts.add(sh.canon(v))
    return terms, concepts, cons


def analyse(plan: dict | None, gold: str, g, sh) -> dict:
    gt = gold_terms(gold, sh)
    g_attrs = {t for t in gt if kind_of(t, g) == "property" and t in g.attrs}
    g_concepts = {t for t in gt if kind_of(t, g) == "concept"}
    out = {"gold_agg": gold_agg(gold)}
    if not plan or not plan.get("focus"):
        return {**out, "reason": "no valid plan"}
    terms, concepts, cons = plan_terms(plan, sh)
    p_attrs = {t for t in terms if t in g.attrs}
    pa = plan_agg(plan)
    out.update(plan_agg=pa, missing_attrs=sorted(g_attrs - p_attrs), extra_attrs=sorted(p_attrs - g_attrs),
               missing_concepts=sorted(g_concepts - concepts))
    extra = [(t, op) for t, op, v in cons if op != "exists" and t not in gt and not str(v).startswith(("$", "['$"))
             and t in g.attrs]
    extra += [(c, "concept") for c in concepts - g_concepts - set(gt)]
    out["extra_conditions"] = [f"{t} {op}" for t, op in extra]
    nodes = []
    for r in plan.get("return") or []:
        t = sh.canon(str(r.get("term")))
        if g.is_object(t) and r.get("show") != "iri" and not r.get("agg"):
            rng = g.ranges_of(t)
            if rng and not any("Concept" in x for x in rng):
                nodes.append(r.get("label"))
    out["node_returns"] = nodes
    ga = out["gold_agg"]
    if pa != ga and (pa, ga) not in SAME:
        out["reason"] = f"aggregation: plan {pa}, gold {ga}"
    elif out["missing_attrs"] and out["extra_attrs"]:
        out["reason"] = f"wrong property: {', '.join(out['extra_attrs'])} instead of {', '.join(out['missing_attrs'])}"
    elif out["missing_attrs"]:
        out["reason"] = f"missing property: {', '.join(out['missing_attrs'])}"
    elif out["missing_concepts"]:
        out["reason"] = f"concept: {', '.join(out['missing_concepts'])} not used"
    elif out["extra_conditions"]:
        out["reason"] = f"extra condition: {', '.join(out['extra_conditions'])}"
    elif nodes:
        out["reason"] = f"returns nodes: {', '.join(nodes)}"
    else:
        out["reason"] = "plan looks right"
    return out


def evaluate(settings, run_dir: Path, dataset: Path, config: str = "ptc", log=print) -> Path:
    from ..kg.ffonto_bridge import FfontoBridge
    from ..kg.schema_graph import SchemaGraph, Shortener
    from ..tools.toolkit import Toolkit
    from .ooc import raw_select

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise SystemExit("needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    sg = Toolkit(settings).kg_schema_graph(select=lambda q: raw_select(br.qa["config"], q, 120))
    g, sh = SchemaGraph.from_dict(sg), Shortener(sg["prefixes"])
    gold = {x["id"]: x for x in (json.loads(ln) for ln in dataset.read_text(encoding="utf-8").splitlines()
                                 if ln.strip())}
    rows = [json.loads(x) for x in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["config"] == config and r["id"] in gold and gold[r["id"]].get("gold_sparql")]
    if not rows:
        raise SystemExit(f"no {config} rows with a gold query in {run_dir} (out-of-catalogue runs only)")
    res = []
    for r in rows:
        a = analyse(r.get("plan"), gold[r["id"]]["gold_sparql"], g, sh)
        f1 = r.get("result_F1") or 0.0
        res.append({"id": r["id"], "family": gold[r["id"]].get("family"), "question": gold[r["id"]]["question"],
                    "F1": f1, "lost": f1 < 0.5, "abstained": bool(r.get("abstained")), **a})
    n, lost = len(res), [x for x in res if x["lost"]]
    reason_kind = lambda x: x["reason"].split(":")[0]  # noqa: E731
    L = [f"# Planning step on its own: {run_dir.name} · {config}", "",
         f"{n} questions · {len(lost)} lost (result F1 < 0.5) · plans read from the run (no model calls)", "",
         "## Why the lost questions were lost (first failing check)", "", "| reason | n | of which abstained |",
         "|---|---|---|"]
    for k_, v in Counter(reason_kind(x) for x in lost).most_common():
        ab = sum(1 for x in lost if reason_kind(x) == k_ and x["abstained"])
        L.append(f"| {k_} | {v} | {ab} |")
    agg_ok = sum(1 for x in res if "plan_agg" in x and (x["plan_agg"] == x["gold_agg"]
                                                         or (x["plan_agg"], x["gold_agg"]) in SAME))
    with_plan = sum(1 for x in res if "plan_agg" in x)
    L += ["", "## Every question (also the ones answered right)", "",
          f"- valid plan: {with_plan}/{n}",
          f"- aggregation as in the gold: {agg_ok}/{with_plan}",
          f"- all gold properties used: {sum(1 for x in res if 'plan_agg' in x and not x['missing_attrs'])}/{with_plan}",
          f"- all gold concepts used: {sum(1 for x in res if 'plan_agg' in x and not x['missing_concepts'])}/{with_plan}",
          f"- no extra condition: {sum(1 for x in res if 'plan_agg' in x and not x['extra_conditions'])}/{with_plan}",
          f"- no node-valued column: {sum(1 for x in res if 'plan_agg' in x and not x['node_returns'])}/{with_plan}",
          "", "## Lost questions by family", "", "| family | lost | main reason |", "|---|---|---|"]
    for fam in sorted({x["family"] for x in lost}):
        sub = [x for x in lost if x["family"] == fam]
        main = Counter(reason_kind(x) for x in sub).most_common(1)[0][0]
        L.append(f"| {fam} | {len(sub)}/{sum(1 for x in res if x['family'] == fam)} | {main} |")
    L += ["", "## Lost questions", "", "| id | family | F1 | reason | question |", "|---|---|---|---|---|"]
    L += [f"| {x['id']} | {x['family']} | {x['F1']:.2f} | {x['reason']} | {x['question']} |" for x in lost]
    out = run_dir / f"plan_eval_{config}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    (run_dir / f"plan_eval_{config}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res),
                                                       encoding="utf-8")
    log("\n".join(L[:30]))
    log(f"-> {out}")
    return out
