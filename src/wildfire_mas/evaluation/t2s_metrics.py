"""Extended NL-to-SPARQL metrics from saved t2s-ablation runs.  (`wfmas t2s-metrics RUN [RUN ...] --datasets F [F ...]`)

No language model is called. Everything except the candidate analysis is read from the runs' items.jsonl;
the candidate analysis re-compiles each saved PtC plan and executes its candidates (read-only, GraphDB).

  1 routing     did the routing send the question to the right path? (in-catalogue -> tested query (CQ),
                out-of-catalogue -> Plan-then-Compile); confusion matrix, accuracy, and CQ choice accuracy
  2 BLEU        n-gram overlap (BLEU-4, Chen & Cherry smoothing 1) between generated and gold query text
  3 token P/R/F1  bag-of-tokens overlap between generated and gold query (the generic F1 of Rony et al.);
                the tokenisation is stated below because the paper does not give one
  4 execution   both queries run; set-level P/R/F1 of the answer rows (ffonto-v2 result_set_prf), averaged
                over questions, with exact match; 95% bootstrap CIs
  5 rank quality  PtC: mean answer F1 of the compiled candidate at each rank i (candidates ranked by the
                compiler's join-path cost); CQ path: rank of the gold CQ in the retrieved hint list (hit@k, MRR)
  6 oracle      the best candidate by answer F1 and by BLEU against the gold query = an upper bound on what
                PtC's answer checks could select
  7 selection   how often the candidate PtC selected (answer checks) is within the top 1 / 3 / 5, and how often
                it is the oracle-best one
  8 validity    share of generated queries that parse as SPARQL (rdflib) and that the endpoint executed
  9 cost        seconds, prompt tokens and model calls per question; GPU energy per 1,000 questions when the
                run was wrapped by gpu_energy (energy.json in the run folder); model storage (ollama list)

Query text normalisation for 2 and 3 (applied to generated and gold alike): comments and PREFIX/BASE
declarations removed; full IRIs shortened with the query's own and the ontology's prefixes; keywords and bare
words lower-cased; variables renamed ?v1, ?v2, ... in order of first use (a different variable name is not an
error); literals kept as written. Tokens: IRIs, prefixed names, variables, literals, numbers, words and
operators/punctuation, each one token."""
from __future__ import annotations

import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r'''<[^<>\s"{}|^`\\]*>(?=[\s.;,)}]|$)'''          # IRI
                   r'''|"(?:[^"\\]|\\.)*"(?:@[A-Za-z-]+|\^\^\S+)?'''     # "literal"@en / ^^type
                   r"""|'(?:[^'\\]|\\.)*'(?:@[A-Za-z-]+|\^\^\S+)?"""
                   r'''|[?$][A-Za-z_]\w*'''                             # variable
                   r'''|[A-Za-z_][\w-]*:[\w.-]*[\w-]|[A-Za-z_][\w-]*:'''  # prefixed name / bare prefix
                   r'''|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'''                # number
                   r'''|[A-Za-z_]\w*'''                                  # keyword / word
                   r'''|&&|\|\||!=|<=|>=|\^\^|[{}().;,*/+\-=<>!|^\[\]@]''')
COMMENT = re.compile(r"(?m)^\s*#.*$|(?<=\s)#[^\n>]*$")
PREFIX_DECL = re.compile(r"(?i)\bPREFIX\s+([A-Za-z_][\w-]*)?:\s*<([^>]*)>|\bBASE\s*<[^>]*>")


def tokens(sparql: str | None, prefixes: dict[str, str] | None = None) -> list[str]:
    """Normalised token list of a SPARQL query (see the module docstring)."""
    if not sparql:
        return []
    pm = dict(prefixes or {})
    for m in PREFIX_DECL.finditer(sparql):
        if m.group(2) is not None:
            pm[m.group(1) or ""] = m.group(2)
    body = PREFIX_DECL.sub(" ", COMMENT.sub(" ", sparql))
    ns = sorted(((v, k) for k, v in pm.items() if v), key=lambda x: -len(x[0]))
    out, var = [], {}
    for t in TOKEN.findall(body):
        if t.startswith("<") and t.endswith(">") and len(t) > 2:
            iri = t[1:-1]
            for base, p in ns:
                if iri.startswith(base) and re.fullmatch(r"[\w.-]*", iri[len(base):]):
                    t = f"{p}:{iri[len(base):]}"
                    break
        elif t[0] in "?$":
            t = var.setdefault(t[1:], f"?v{len(var) + 1}")
        elif re.fullmatch(r"[A-Za-z_]\w*", t):
            t = t.lower()
        out.append(t)
    return out


def _ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu_stats(pred: list[str], gold: list[str], n: int = 4) -> tuple[list[int], list[int], int, int]:
    """(matches per order, totals per order, len(pred), len(gold))."""
    m, t = [], []
    for k in range(1, n + 1):
        p, g = _ngrams(pred, k), _ngrams(gold, k)
        m.append(sum(min(c, g[x]) for x, c in p.items()))
        t.append(max(0, len(pred) - k + 1))
    return m, t, len(pred), len(gold)


def _bleu(m, t, lp, lg, eps: float = 0.1) -> float:
    if lp == 0:
        return 0.0
    logs = [math.log((mi if mi > 0 else eps) / ti) if ti > 0 else math.log(eps) for mi, ti in zip(m, t)]
    bp = 1.0 if lp > lg else math.exp(1 - lg / lp)
    return bp * math.exp(sum(logs) / len(logs))


def sentence_bleu(pred: list[str], gold: list[str]) -> float:
    """BLEU-4 with smoothing method 1 (Chen & Cherry 2014): zero n-gram counts replaced by 0.1."""
    return _bleu(*bleu_stats(pred, gold))


def corpus_bleu(pairs: list[tuple[list[str], list[str]]]) -> float:
    acc_m, acc_t, lp, lg = [0] * 4, [0] * 4, 0, 0
    for p, g in pairs:
        m, t, a, b = bleu_stats(p, g)
        acc_m = [x + y for x, y in zip(acc_m, m)]
        acc_t = [x + y for x, y in zip(acc_t, t)]
        lp, lg = lp + a, lg + b
    return _bleu(acc_m, acc_t, lp, lg)


def token_prf(pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    """Multiset token overlap: P = |pred ∩ gold| / |pred|, R = |pred ∩ gold| / |gold|, F1 their harmonic mean."""
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    ov = sum((Counter(pred) & Counter(gold)).values())
    p, r = ov / len(pred), ov / len(gold)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def route_of(row: dict) -> str | None:
    """'cq' or 'ptc' for a hybrid row, from the run's mode_used (None for single-path configs)."""
    mode = str(row.get("mode_used") or "")
    if mode.startswith("ptc"):
        return "ptc"
    if mode.startswith("cq"):
        return "cq"
    if mode == "nothing":
        return "cq" if row.get("cq_used") else "ptc"
    return None


def gold_route(item: dict) -> str:
    return "ptc" if item.get("gold_sparql") else "cq"


def hint_rank(hints: list[str] | None, gold: str | None) -> int | None:
    if not gold or not hints:
        return None
    return hints.index(gold) + 1 if gold in hints else None


def mean_ci(xs: list[float], n: int = 2000, seed: int = 7) -> str:
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return "-"
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return f"{m:.3f}"
    rnd = random.Random(seed)
    bs = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return f"{m:.3f} [{bs[int(.025 * n)]:.3f}, {bs[int(.975 * n)]:.3f}]"


def _avg(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{sum(xs) / len(xs):.3f}" if xs else "-"


def _pct(a: int, b: int) -> str:
    return f"{a / b:.0%} ({a}/{b})" if b else "-"


def parses(sparql: str) -> bool | None:
    """True/False if rdflib is installed, else None (not checked)."""
    try:
        from rdflib.plugins.sparql import prepareQuery
    except Exception:  # noqa: BLE001
        return None
    try:
        prepareQuery(sparql)
        return True
    except Exception:  # noqa: BLE001
        return False


def model_storage() -> list[tuple[str, str]]:
    """(model, size) from `ollama list`, empty if ollama is not reachable from here."""
    import subprocess

    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for ln in out.splitlines()[1:]:
        parts = re.split(r"\s{2,}", ln.strip())
        if len(parts) >= 3:
            rows.append((parts[0], parts[2]))
    return rows


# ------------------------------------------------------------------------------------------- candidate replay
def replay_candidates(settings, rows: list[dict], items: dict, k: int = 5, log=print) -> dict[str, dict]:
    """For each PtC row with a saved plan: re-compile the plan (all rules on), execute up to k candidates and
    score each against the gold rows (answer F1) and the gold query (BLEU). No model calls."""
    import asyncio
    import copy
    import importlib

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
        raise SystemExit("the candidate analysis needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data "
                         "(or pass --no-replay)")
    config_, kgm = br.qa["config"], br.qa.get("kg")
    M = importlib.import_module("qa.metrics")
    sel = lambda q: raw_select(config_, q, 120)  # noqa: E731
    tk = Toolkit(settings)
    sg = tk.kg_schema_graph(select=sel)
    g, prefixes = SchemaGraph.from_dict(sg), sg["prefixes"]
    sh = Shortener(prefixes)
    cat = Catalog.from_dict(tk.kg_schema_catalog(select=sel, live=False))
    vidx = ValueIndex.build(sel, g, sh)
    cache: dict[str, dict] = {}

    def run(q: str) -> dict:
        if q not in cache:
            cache[q] = display_select(config_, kgm, q, timeout=20)
        return cache[q]

    out = {}
    todo = [r for r in rows if r.get("plan") and items.get(r["id"], {}).get("gold_sparql")]
    for i, r in enumerate(todo, 1):
        it = items[r["id"]]
        gold_q = it["gold_sparql"]
        gold_rows = run(gold_q).get("rows") or []
        ctx = {"record": it.get("record"), "date": it.get("date")}
        if ctx["record"]:
            ctx["record_class"] = asyncio.run(pe.record_class(ctx["record"], g, sh, run))
        try:
            linked = pe.link_terms(it["question"], cat, g, sh, [],
                                   seeds=[ctx["record_class"]] if ctx.get("record_class") else None, value_index=vidx)
            plan, _, probs = pe.prepare_plan(copy.deepcopy(r["plan"]), it["question"], ctx, linked, g, sh, cat, vidx)
            cands = compile_plan(plan, g, prefixes, k=k, context=ctx)
        except (PlanError, KeyError, TypeError, ValueError) as e:
            out[r["id"]] = {"error": f"{e.__class__.__name__}: {e}"[:120], "cands": []}
            continue
        gt = tokens(gold_q, prefixes)
        cs = []
        for c in cands:
            res = run(c.sparql)
            got = [{kk: v for kk, v in x.items() if not kk.startswith("_n_")} for x in res.get("rows") or []]
            cs.append({"F1": M.result_set_prf(got, gold_rows)[2] if res.get("ok", True) else 0.0,
                       "BLEU": sentence_bleu(tokens(c.sparql, prefixes), gt), "ok": bool(res.get("ok", True))})
        out[r["id"]] = {"cands": cs, "checks_failed": bool(probs)}
        if i % 10 == 0:
            log(f"  replayed {i}/{len(todo)}")
    return out


# ------------------------------------------------------------------------------------------------- report
def evaluate(settings, run_dirs: list[Path], datasets: list[Path], replay: bool = True, k: int = 5,
             log=print) -> Path:
    items: dict[str, dict] = {}
    for ds in datasets:
        for ln in ds.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                x = json.loads(ln)
                items[x["id"]] = x
    rows = []
    for rd in run_dirs:
        for ln in (rd / "items.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["_run"] = rd.name
                rows.append(r)
    rows = [r for r in rows if r["id"] in items]
    if not rows:
        raise SystemExit("no rows of these runs match the dataset ids: pass the datasets the runs used")
    prefixes = {}
    try:
        from ..kg.ffonto_bridge import FfontoBridge

        prefixes = dict(getattr(FfontoBridge(settings).qa.get("config"), "PREFIXES", {}) or {})
    except Exception:  # noqa: BLE001
        pass
    by = defaultdict(list)
    for r in rows:
        by[r["config"]].append(r)
    configs = list(by)
    ooc = lambda r: bool(items[r["id"]].get("gold_sparql"))  # noqa: E731

    L = [f"# Extended NL-to-SPARQL metrics: {', '.join(d.name for d in run_dirs)}", "",
         f"{len(rows)} rows · {len({r['id'] for r in rows})} questions · configurations: {', '.join(configs)} · "
         "no model calls", ""]

    # ---- overview
    L += ["## Overview", "",
          "| set | configuration | n | exec F1 [95% CI] | exact | exec P | exec R | BLEU-4 | token F1 | "
          "valid queries | s / question | prompt tokens |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    text_pairs: dict[str, list] = {}
    for c in configs:
        text_pairs[c] = [(tokens(r.get("sparql"), prefixes), tokens(items[r["id"]]["gold_sparql"], prefixes))
                         for r in by[c] if ooc(r)]
    for set_name, keep in (("out-of-catalogue", ooc), ("in-catalogue", lambda r: not ooc(r))):
        for c in configs:
            rs = [r for r in by[c] if keep(r)]
            if not rs:
                continue
            pairs = text_pairs[c] if set_name == "out-of-catalogue" else []
            sb = [sentence_bleu(p, g) for p, g in pairs]
            tf = [token_prf(p, g)[2] for p, g in pairs]
            gen = [r for r in rs if r.get("sparql")]
            secs = [r.get("seconds") for r in rs if r.get("seconds") is not None]
            toks = [r.get("prompt_tokens_actual") or r.get("prompt_tokens") for r in rs]
            toks = [t for t in toks if t]
            L.append(f"| {set_name} | {c} | {len(rs)} | {mean_ci([r.get('result_F1') or 0 for r in rs])} | "
                     f"{_avg([1.0 if r.get('exact') else 0.0 for r in rs])} | "
                     f"{_avg([r.get('result_P') or 0.0 for r in rs])} | {_avg([r.get('result_R') or 0.0 for r in rs])} | "
                     f"{_avg(sb) if sb else '-'} | {_avg(tf) if tf else '-'} | "
                     f"{_pct(sum(1 for r in gen if r.get('exec_ok')), len(rs))} | "
                     f"{statistics.median(secs):.1f} | {int(statistics.median(toks)) if toks else '-'} |")
    L += ["", "exec = both queries executed, answer rows compared (metric 4); P/R are averaged over questions "
              "(a question with no answer counts 0). BLEU-4 and token F1 need a gold query text, which only the "
              "out-of-catalogue sets have. valid = a query was produced and the endpoint executed it.", ""]

    # ---- 1 routing
    hy = [c for c in configs if any(route_of(r) for r in by[c])]
    if hy:
        L += ["## 1. Routing: tested query (CQ) or Plan-then-Compile", "",
              "Gold route: in-catalogue question → CQ (incl. a correct \"nothing\"); out-of-catalogue → PtC.", "",
              "| configuration | n | accuracy | in-cat → CQ | in-cat → PtC | out-of-cat → PtC | out-of-cat → CQ | "
              "CQ choice correct (in-cat, routed to CQ) |", "|---|---|---|---|---|---|---|---|"]
        for c in hy:
            rs = [r for r in by[c] if route_of(r)]
            cm = Counter((gold_route(items[r["id"]]), route_of(r)) for r in rs)
            acc = sum(v for (g_, p_), v in cm.items() if g_ == p_)
            incq = [r for r in rs if gold_route(items[r["id"]]) == "cq" and route_of(r) == "cq" and r.get("gold_cq")]
            okc = sum(1 for r in incq if r.get("cq_used") == r.get("gold_cq"))
            L.append(f"| {c} | {len(rs)} | {_pct(acc, len(rs))} | {cm[('cq', 'cq')]} | {cm[('cq', 'ptc')]} | "
                     f"{cm[('ptc', 'ptc')]} | {cm[('ptc', 'cq')]} | {_pct(okc, len(incq))} |")
        L += ["", "Answer quality by routing decision (exec F1):", "",
              "| configuration | right route | wrong route |", "|---|---|---|"]
        for c in hy:
            rs = [r for r in by[c] if route_of(r)]
            right = [r.get("result_F1") or 0 for r in rs if route_of(r) == gold_route(items[r["id"]])]
            wrong = [r.get("result_F1") or 0 for r in rs if route_of(r) != gold_route(items[r["id"]])]
            L.append(f"| {c} | {_avg(right)} (n={len(right)}) | {_avg(wrong)} (n={len(wrong)}) |")
        L.append("")

    # ---- 2 + 3 text overlap detail
    if any(text_pairs.values()):
        L += ["## 2–3. Query-text overlap with the gold query (out-of-catalogue questions)", "",
              "| configuration | n | BLEU-4, mean of sentences | BLEU-4, corpus | token P | token R | token F1 |",
              "|---|---|---|---|---|---|---|"]
        for c in configs:
            pairs = text_pairs[c]
            if not pairs:
                continue
            prf = [token_prf(p, g) for p, g in pairs]
            L.append(f"| {c} | {len(pairs)} | {mean_ci([sentence_bleu(p, g) for p, g in pairs])} | "
                     f"{corpus_bleu([(p, g) for p, g in pairs if p]):.3f} | {_avg([x[0] for x in prf])} | "
                     f"{_avg([x[1] for x in prf])} | {_avg([x[2] for x in prf])} |")
        L += ["", "A question without a generated query (declined) scores 0. Text overlap rewards a query that "
                  "looks like the gold one; two different queries can return the same correct answer, which is "
                  "why the execution metric (4) is the main one and text overlap is reported alongside it.", ""]
        L += ["Text overlap vs correctness (all configurations, out-of-catalogue questions):", "",
              "| answer | n | mean BLEU-4 | mean token F1 |", "|---|---|---|---|"]
        for lab, keep in (("exactly right (exec F1 = 1)", lambda r: (r.get("result_F1") or 0) == 1.0),
                          ("partly right (0 < F1 < 1)", lambda r: 0 < (r.get("result_F1") or 0) < 1.0),
                          ("wrong or none (F1 = 0)", lambda r: (r.get("result_F1") or 0) == 0)):
            sub = [r for r in rows if ooc(r) and keep(r)]
            pp = [(tokens(r.get("sparql"), prefixes), tokens(items[r["id"]]["gold_sparql"], prefixes)) for r in sub]
            L.append(f"| {lab} | {len(sub)} | {_avg([sentence_bleu(p, g) for p, g in pp])} | "
                     f"{_avg([token_prf(p, g)[2] for p, g in pp])} |")
        L.append("")

    # ---- 4 execution detail
    L += ["## 4. Execution: answer-set precision / recall / F1", "",
          "| configuration | set | n | precision | recall | F1 [95% CI] | exact |", "|---|---|---|---|---|---|---|"]
    for c in configs:
        for lab, keep in (("out-of-catalogue", ooc), ("in-catalogue, answerable",
                                                       lambda r: not ooc(r) and r.get("answerable")),
                          ("in-catalogue, gold empty", lambda r: not ooc(r) and r.get("answerable") is False)):
            sub = [r for r in by[c] if keep(r)]
            if sub:
                L.append(f"| {c} | {lab} | {len(sub)} | {_avg([r.get('result_P') or 0.0 for r in sub])} | "
                         f"{_avg([r.get('result_R') or 0.0 for r in sub])} | "
                         f"{mean_ci([r.get('result_F1') or 0 for r in sub])} | "
                         f"{_avg([1.0 if r.get('exact') else 0.0 for r in sub])} |")
    L.append("")

    # ---- 5 retrieval rank (CQ path)
    inc = [r for r in rows if not ooc(r) and r.get("gold_cq") and r.get("hints")]
    if inc:
        seen, ranks = set(), []
        for r in inc:
            if r["id"] not in seen:
                seen.add(r["id"])
                ranks.append(hint_rank(r["hints"], r["gold_cq"]))
        n = len(ranks)
        L += ["## 5a. Retrieval quality on the CQ path (in-catalogue)", "",
              "The planner is shown the CQs of the k = 8 most similar labelled questions, in similarity order. "
              "Rank of the gold CQ in that list:", "",
              "| hit@1 | hit@3 | hit@5 | hit@8 | MRR | not retrieved |", "|---|---|---|---|---|---|",
              f"| {_pct(sum(1 for x in ranks if x and x <= 1), n)} | {_pct(sum(1 for x in ranks if x and x <= 3), n)} | "
              f"{_pct(sum(1 for x in ranks if x and x <= 5), n)} | {_pct(sum(1 for x in ranks if x and x <= 8), n)} | "
              f"{sum(1 / x for x in ranks if x) / n:.3f} | {_pct(sum(1 for x in ranks if not x), n)} |", ""]

    # ---- 5b-7 candidates
    ptc_rows = [r for c in configs for r in by[c] if c == "ptc" and ooc(r)]
    if replay and ptc_rows:
        log(f"replaying {len(ptc_rows)} PtC plans (k = {k} candidates each, read-only queries) ...")
        rep = replay_candidates(settings, ptc_rows, items, k=k, log=log)
        have = {q: v for q, v in rep.items() if v.get("cands")}
        L += [f"## 5b. PtC candidate quality by rank (k = {k}, ranked by join-path cost)", "",
              f"{len(have)} of {len(ptc_rows)} saved plans re-compiled; a rank that a question does not have is "
              "left out of that rank's mean.", "", "| rank | questions with this rank | mean answer F1 | "
              "exactly right | mean BLEU-4 |", "|---|---|---|---|---|"]
        for i in range(k):
            cs = [v["cands"][i] for v in have.values() if len(v["cands"]) > i]
            if cs:
                L.append(f"| {i + 1} | {len(cs)} | {_avg([x['F1'] for x in cs])} | "
                         f"{_avg([1.0 if x['F1'] == 1.0 else 0.0 for x in cs])} | {_avg([x['BLEU'] for x in cs])} |")
        L += ["", "## 6. Oracle: the best candidate an ideal selector could pick", "",
              "| selector | mean answer F1 | exactly right |", "|---|---|---|"]
        for kk in (1, 3, k):
            best = [max(x["F1"] for x in v["cands"][:kk]) for v in have.values()]
            L.append(f"| oracle by answer F1, top {kk} | {_avg(best)} | {_avg([1.0 if b == 1.0 else 0.0 for b in best])} |")
        byb = [max(v["cands"], key=lambda x: x["BLEU"])["F1"] for v in have.values()]
        L.append(f"| oracle by BLEU to the gold query, top {k} | {_avg(byb)} | "
                 f"{_avg([1.0 if b == 1.0 else 0.0 for b in byb])} |")
        actual = [r.get("result_F1") or 0 for r in ptc_rows if r["id"] in have]
        L.append(f"| **PtC's answer checks (actual)** | {_avg(actual)} | "
                 f"{_avg([1.0 if a == 1.0 else 0.0 for a in actual])} |")
        L += ["", "The oracle uses the gold answer, so it is an upper bound, not a usable selector. The gap "
                  "between the actual row and the top-k oracle is what better candidate selection could still win; "
                  "the gap between the top-k oracle and 1.0 needs a better plan.", ""]
        sr = [r.get("selected_rank") for r in ptc_rows if r.get("selected_rank")]
        n_ans = len(sr)
        L += ["## 7. Selection: which candidate PtC's answer checks picked", "",
              f"{n_ans} answered PtC questions (declined ones have no selected candidate).", "",
              "| within top 1 | within top 3 | within top 5 | picked the oracle-best candidate |", "|---|---|---|---|"]
        pick_best = 0
        for r in ptc_rows:
            v = have.get(r["id"])
            if v and r.get("selected_rank") and r["selected_rank"] <= len(v["cands"]):
                if v["cands"][r["selected_rank"] - 1]["F1"] >= max(x["F1"] for x in v["cands"]) - 1e-9:
                    pick_best += 1
        L.append(f"| {_pct(sum(1 for x in sr if x <= 1), n_ans)} | {_pct(sum(1 for x in sr if x <= 3), n_ans)} | "
                 f"{_pct(sum(1 for x in sr if x <= 5), n_ans)} | {_pct(pick_best, n_ans)} |")
        L.append("")

    # ---- 8 validity
    L += ["## 8. Query validity", "", "| configuration | query produced | parses as SPARQL | executed by the endpoint | "
          "non-empty answer |", "|---|---|---|---|---|"]
    for c in configs:
        rs = by[c]
        gen = [r for r in rs if r.get("sparql")]
        pv = [parses(r["sparql"]) for r in gen]
        pv_s = "not checked (rdflib missing)" if any(x is None for x in pv) else _pct(sum(pv), len(gen))
        L.append(f"| {c} | {_pct(len(gen), len(rs))} | {pv_s} | "
                 f"{_pct(sum(1 for r in gen if r.get('exec_ok')), len(gen))} | "
                 f"{_pct(sum(1 for r in rs if r.get('non_empty')), len(rs))} |")
    L += ["", "PtC and the CQ path never send the model's text to the endpoint: PtC's queries are compiled, the "
              "CQ's are tested templates. A missing query means the pipeline declined.", ""]

    # ---- 9 cost
    L += ["## 9. Cost", "", "| configuration | seconds mean / median / p90 | prompt tokens median | "
          "model calls mean |", "|---|---|---|---|"]
    for c in configs:
        s = sorted(r["seconds"] for r in by[c] if r.get("seconds") is not None)
        t = [r.get("prompt_tokens_actual") or r.get("prompt_tokens") for r in by[c]]
        t = [x for x in t if x]
        a = [r.get("attempts") for r in by[c] if isinstance(r.get("attempts"), (int, float))]
        if s:
            L.append(f"| {c} | {sum(s) / len(s):.1f} / {statistics.median(s):.1f} / "
                     f"{s[min(len(s) - 1, int(.9 * len(s)))]:.1f} | {int(statistics.median(t)) if t else '-'} | "
                     f"{_avg(a)} |")
    for rd in run_dirs:
        ef = rd / "energy.json"
        if ef.exists():
            e = json.loads(ef.read_text(encoding="utf-8"))
            run_rows = [r for r in rows if r["_run"] == rd.name]
            n = len(run_rows)
            run_cfgs = sorted({r["config"] for r in run_rows})
            wh = e.get("net_wh", e.get("total_wh"))
            L += ["", f"GPU energy ({rd.name}, {e.get('gpus')} GPU(s), sampled every {e.get('interval_s')} s): "
                      f"{e.get('total_wh'):.1f} Wh total, {e.get('idle_w', 0):.0f} W idle baseline, "
                      f"{wh:.1f} Wh above idle over {n} question×configuration runs = "
                      f"**{wh / n * 1000:.0f} Wh per 1,000 questions**" + (" (several configurations in this run: measure one configuration per run to attribute it)"
                         if len(run_cfgs) > 1 else f" ({run_cfgs[0]})")]
    st = model_storage()
    if st:
        L += ["", "Model storage (`ollama list`): " + ", ".join(f"{m} {s}" for m, s in st
                                                              if any(x in m for x in ("qwen", "bge", "gpt-oss")))]
    L.append("")
    out = run_dirs[0] / "t2s_metrics.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L[:40]))
    log(f"-> {out}")
    return out
