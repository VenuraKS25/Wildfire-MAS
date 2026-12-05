"""#13 Text-to-SPARQL step ablation (`wfmas t2s-ablation`).

Runs ffonto-v2's text-to-SPARQL on the Part A knowledge-graph questions whose record or weather day is in
GraphDB, in six configurations, on exactly the same questions:

  zero_shot          the model writes the whole query with no examples (no retrieval at all)
  naive              the model writes the whole query; the retrieved CQ queries are shown as examples (plain RAG)
  plus               context binding + schema linking + template adaptation + execution feedback
  plus-no_bind       plus without context binding (the model must bind ?record / ?date itself)
  plus-no_schema     plus without schema linking (no ontology concepts matched to the question)
  plus-no_template   plus without template adaptation (no nearest CQ query to edit)
  plus-no_feedback   plus without the regeneration on an empty / too large result
  template_retrieval no LLM at all: run the tested query of the nearest example's CQ (rule-based template)
  template_planner   the Wildfire-MAS path: the planner (LLM) picks the CQ, code runs the tested query
  compact            Wildfire-MAS compact generator: retrieved cards, pruned rules, compressed example,
                     pointer cards, prompt within 35 % of the context window, static check, one repair
  compact-patch      compact, but the model answers with a base query id + edits (pointer + patch)

Every LLM configuration also records the prompt size (estimated tokens, same estimator for all) and its
share of the context window, so accuracy can be compared with prompt cost.

The CQ hints come from the same retrieval as in the system: the CQ labels of the embedding-nearest labelled
questions (from the dev split with --example-pool dev). Scored against the gold CQ's rows:
  exec_ok      the query ran;   non_empty   it returned rows
  result P/R/F1  answer-set overlap with the gold rows (KGQA style);   exact   F1 = 1
  hint_hit     the gold CQ was among the hints shown to the generator (retrieval quality; *-planner_hint
               put the planner's CQ first, *-oracle_hint the gold CQ: an upper bound, not a system result)
"""
from __future__ import annotations

import importlib
import json
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

from .metrics import bootstrap_ci, mcnemar

QUERY_TIMEOUT = 20          # seconds per SPARQL query (GraphDB stops it server-side)

CONFIGS = {
    "zero_shot": ("naive", {}),
    "naive": ("naive", {}),
    "plus": ("plus", {}),
    "plus-no_bind": ("plus", {"T2S_BIND_CONTEXT": False}),
    "plus-no_schema": ("plus", {"T2S_SCHEMA_LINK": False}),
    "plus-no_template": ("plus", {"T2S_ADAPT_TEMPLATE": False}),
    "plus-no_feedback": ("plus", {"T2S_EXEC_FEEDBACK": False}),
    "template_retrieval": ("template", {}),
    "template_planner": ("template", {}),
    "compact": ("compact", {"mode": "write"}),
    "compact-patch": ("compact", {"mode": "patch"}),
    # where the example query comes from: the planner's chosen CQ first (what the system can know), or the
    # gold CQ first (an upper bound, NOT a system result: separates retrieval errors from generation errors)
    "plus-planner_hint": ("plus", {"hints": "planner"}),
    "compact-planner_hint": ("compact", {"mode": "write", "hints": "planner"}),
    "plus-oracle_hint": ("plus", {"hints": "oracle"}),
    "compact-oracle_hint": ("compact", {"mode": "write", "hints": "oracle"}),
    # Plan-then-Compile (kg/ptc_engine.py): the LLM writes a plan, code writes the query
    "ptc": ("ptc", {}),
    "ptc-planner_hint": ("ptc", {"hints": "planner"}),
    "ptc-k1": ("ptc", {"k": 1}),                         # no alternatives: cheapest query graph only
    "ptc-norepair": ("ptc", {"repairs": 0}),
    "ptc-nocontract": ("ptc", {"contract": False}),      # first non-empty candidate, no contract checks
    "ptc-unconstrained": ("ptc", {"constrained": False}),  # plain JSON mode, terms validated after decoding
    # retrieval at plan level: the tested plans of the retrieved CQs are shown to copy and adapt
    "ptc-exemplar": ("ptc", {"exemplars": True}),
    # leave-one-CQ-out: the gold CQ's plan (and the gold CQ as a hint) is withheld, so the model must adapt the
    # plan of a DIFFERENT CQ - how well the method handles questions no tested query covers
    "ptc-exemplar-loo": ("ptc", {"exemplars": True, "loo": True}),
    # the proposed pipeline: planner's CQ -> next retrieved CQs (execution-guided) -> ptc-exemplar -> nothing
    "hybrid": ("hybrid", {}),
    "hybrid-noptc": ("hybrid", {"ptc": False}),           # the CQ cascade alone (what PtC adds on top)
    "hybrid-nocascade": ("hybrid", {"cascade": 0}),       # planner's CQ, then PtC (what the cascade adds)
    # hybrid2: the planner's "no CQ fits" goes straight to PtC (no cascade); a CQ answer is checked against the
    # question's answer type - a count / extreme / threshold question answered by a multi-row CQ listing is
    # tried with PtC, which either answers it or abstains (then the CQ answer stays)
    "hybrid2": ("hybrid", {"v2": True, "ptc_config": "ptc"}),
    "hybrid2-noshape": ("hybrid", {"v2": True, "shape": False, "ptc_config": "ptc"}),
    # the same routing with free SPARQL generation as the no-CQ engine (the alternative to PtC)
    "hybrid2-compact": ("hybrid", {"v2": True, "ptc_config": "compact"}),
    # hybrid2 + trust an empty result of the planner's CQ: if the CQ the planner chose ran without error and found
    # nothing, the answer is "nothing" (no cascade, no fallback). PtC still answers when no CQ fits or when the CQ
    # answer has the wrong shape. Chosen on the Part A DEV split, confirmed on test.
    "hybrid2-trust": ("hybrid", {"v2": True, "trust_empty": True, "ptc_config": "ptc"}),
    "hybrid2-trust-noshape": ("hybrid", {"v2": True, "trust_empty": True, "shape": False, "ptc_config": "ptc"}),
    # linking version 1 (word matching only, frozen): isolates what linking v2 (meaning + stored names) adds
    "ptc-v1link": ("ptc", {"link2": False}),
}
# a question that asks for a computed answer (a CQ listing does not compute it) - one definition, shared with the
# KG agent so the system routes exactly as evaluated
from ..kg.t2s_router import AGG_CUE  # noqa: E402
PTC_CONFIGS = ["ptc", "ptc-planner_hint", "ptc-k1", "ptc-norepair", "ptc-nocontract", "ptc-unconstrained",
               "ptc-exemplar", "ptc-exemplar-loo", "ptc-v1link"]
HYBRID_CONFIGS = ["hybrid", "hybrid-noptc", "hybrid-nocascade", "hybrid2", "hybrid2-noshape", "hybrid2-compact",
                  "hybrid2-trust", "hybrid2-trust-noshape"]
DEFAULT_CONFIGS = ["template_retrieval", "template_planner", "zero_shot", "naive", "plus", "plus-no_bind",
                   "plus-no_schema", "plus-no_template", "plus-no_feedback", "compact", "compact-patch",
                   "plus-planner_hint", "compact-planner_hint", "plus-oracle_hint", "compact-oracle_hint"]
FLAGS = ("T2S_BIND_CONTEXT", "T2S_SCHEMA_LINK", "T2S_ADAPT_TEMPLATE", "T2S_EXEC_FEEDBACK")


def _ci(v) -> str:
    v = [float(x) for x in v if x is not None]
    if not v:
        return "-"
    m, lo, hi = bootstrap_ci(v)
    return f"{m:.3f} [{lo:.3f}-{hi:.3f}]"


def _ollama_context(base: str, model: str) -> int | None:
    """The context length Ollama actually runs the model with (from /api/ps; None if unknown)."""
    try:
        import requests

        for m in requests.get(f"{base.rstrip('/')}/api/ps", timeout=5).json().get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return int(m.get("context_length") or 0) or None
    except Exception:  # noqa: BLE001
        return None
    return None


def check_window(base: str, model: str, need: int, log=print) -> int | None:
    """Load the model with one tiny request and read the context length Ollama really uses.
    Exits when it is below `need` (Ollama cuts the start of longer prompts without an error)."""
    try:
        import requests

        r = requests.post(f"{base.rstrip('/')}/api/generate", json={"model": model, "prompt": "hi", "stream": False,
                                                                   "options": {"num_predict": 1}}, timeout=300)
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001 - no model means every LLM row would be an error: stop now
        raise SystemExit(f"cannot run {model} on Ollama at {base} ({e.__class__.__name__}: {str(e)[:160]}).\n"
                         "Start Ollama (sudo systemctl restart ollama, or ollama serve), check `ollama ps`, rerun.")
    ctx = _ollama_context(base, model)
    if ctx is not None and ctx < need:
        raise SystemExit(
            f"Ollama runs {model} with a {ctx}-token context window; this run needs {need}.\n"
            "Prompts longer than the window are cut silently, so the results would not be valid.\n"
            "Fix: give the Ollama server OLLAMA_CONTEXT_LENGTH=8192 (see EVALUATION_GUIDE step 0.5), restart it,\n"
            "and check that `ollama ps` shows CONTEXT 8192. To run anyway, add --allow-small-window.")
    log(f"Ollama context window for {model}: {ctx or 'unknown'} tokens")
    return ctx


def t2s_ablation(settings, dataset: Path, split: str = "test", configs: list[str] | None = None,
                 model: str | None = None, limit: int | None = None, example_pool: str = "dev", k: int = 8,
                 hints: int = 3, context_window: int | None = None, budget_share: float | None = None,
                 allow_small_window: bool = False, answerable_only: bool = False, sample: int | None = None,
                 log=print) -> Path:
    from ..kg.ffonto_bridge import FfontoBridge

    br = FfontoBridge(settings, model)
    if not (br.configured and br.available()):
        raise SystemExit("needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    qa = br.qa
    config, cqs = qa["config"], qa["cqs"]
    pipeline = importlib.import_module("qa.pipeline")
    M = importlib.import_module("qa.metrics")
    ev = importlib.import_module("qa.evaluate")
    if model:
        config.SPARQL_MODEL = model
    if not allow_small_window:      # before any work: a too-small window invalidates every LLM row
        check_window(getattr(config, "OLLAMA_URL", "http://localhost:11434"), config.SPARQL_MODEL,
                     int(context_window or settings.get("llm.context_window", 8192)), log)
    items = [json.loads(x) for x in dataset.read_text(encoding="utf-8").splitlines() if x.strip()]
    # the example pool and the planner's examples always come from Part A (an OOC set has no dev split)
    pool_dataset = dataset if any(i.get("split") == "dev" for i in items) else \
        settings.path("eval/datasets/golden_partA.jsonl")
    pool = items if pool_dataset == dataset else \
        [json.loads(x) for x in Path(pool_dataset).read_text(encoding="utf-8").splitlines() if x.strip()]
    allowed = {i["question"].strip().lower() for i in pool if i.get("split") == "dev"} if example_pool == "dev" else None
    items = [i for i in items if (split == "all" or i.get("split") == split) and i.get("gold_route") == "kg"
             and (i.get("gold_cq") in cqs.REGISTRY or i.get("gold_sparql"))]
    ooc = any(i.get("gold_sparql") for i in items)
    for i in items:
        i.setdefault("gold_cq", None)
    lookup, dates = ev._record_lookup(), ev._weather_dates()
    chosen = []
    for it in items:
        if it.get("gold_sparql"):                   # out-of-catalogue item: its context is given explicitly
            chosen.append((it, {"iri": it["record"]} if it.get("record") else None, it.get("date")))
            continue
        e = {"question": it["question"], "answer": it.get("gold_answer", ""), "route": "kg", "cq": it["gold_cq"],
             "source": it.get("source"), "modality": it.get("modality")}
        rec, day = ev.match_context(e, lookup, dates)
        if rec or day:
            chosen.append((it, rec, day))
    if not chosen:
        raise SystemExit("no test question has its record or weather day in GraphDB")
    kgm = qa.get("kg")
    if limit:
        random.Random(3).shuffle(chosen)
        chosen = chosen[:limit]
    log(f"{len(chosen)} KG questions with data in GraphDB · SPARQL model {config.SPARQL_MODEL}")
    # gold rows and retrieved hints once per question (identical for every configuration)
    prepared = []
    for it, rec, day in chosen:
        try:
            if it.get("gold_sparql"):
                from .ooc import display_select

                res = display_select(config, kgm, it["gold_sparql"], timeout=30)
                gold = res["rows"] if res.get("ok") else None
            else:
                gold = cqs.run_cq(it["gold_cq"], record=rec["iri"] if rec else None, date=day)["rows"]
        except Exception:  # noqa: BLE001
            gold = None
        near = br.nearest_examples(it["question"], k=k, exclude_self=True, allowed=allowed) or []
        # the distinct CQ labels of the nearest dev examples, nearest first (as the planner passes them on)
        hs = list(dict.fromkeys(e["label"] for e in near if e.get("label") in cqs.REGISTRY))[:hints]
        prepared.append((it, rec, day, gold, hs))
    # a gold answer with no values (no rows, or only identifiers) cannot tell methods apart: result F1 counts
    # "empty vs empty" as a perfect match. Such questions are reported separately (did the method say nothing?)
    values = getattr(M, "_cells", None)
    nvals = (lambda rows: len(values(rows)) if rows else 0) if values else (lambda rows: len(rows or []))
    answerable = {id(p[0]): bool(p[3]) and nvals(p[3]) > 0 for p in prepared}
    log(f"answerable (gold answer has values): {sum(answerable.values())} of {len(prepared)}")
    if answerable_only:
        prepared = [p for p in prepared if answerable[id(p[0])]]
        if not prepared:
            raise SystemExit("no question has a gold answer with values")
    if sample and sample < len(prepared):
        # a quick check: round-robin over the gold CQs (every CQ represented), fixed seed
        by_cq: dict[str, list] = {}
        for p_ in prepared:
            by_cq.setdefault(p_[0]["gold_cq"] or p_[0].get("family"), []).append(p_)
        rnd = random.Random(5)
        for v in by_cq.values():
            rnd.shuffle(v)
        picked, i = [], 0
        while len(picked) < sample:
            for v in by_cq.values():
                if i < len(v) and len(picked) < sample:
                    picked.append(v[i])
            i += 1
        prepared = picked
        log(f"stratified sample: {len(prepared)} questions over {len(by_cq)} gold CQs")
    saved = {f: getattr(config, f) for f in FLAGS}
    window = int(context_window or settings.get("llm.context_window", 8192))
    share = float(budget_share or settings.get("t2s.budget_share", 0.35))
    try:
        llm_mod = importlib.import_module("qa.llm")
    except ImportError:
        llm_mod = None
    captured: list[int] = []
    orig_chat = getattr(llm_mod, "chat_json", None) if llm_mod else None

    def counting_chat(system, user, *a, **kw):           # measure ffonto-v2 prompts with the same estimator
        captured.append(len(str(system)) + len(str(user)))
        return orig_chat(system, user, *a, **kw)

    tk = planner = wllm = cat = None
    names = configs or DEFAULT_CONFIGS
    bad = [n for n in names if n not in CONFIGS]
    if bad:                                   # check before any model call: a typo must not cost an hour
        import difflib

        raise SystemExit("unknown configuration(s): " + ", ".join(
            f"{b}" + (f" (did you mean {difflib.get_close_matches(b, list(CONFIGS), n=1)[0]}?)"
                      if difflib.get_close_matches(b, list(CONFIGS), n=1) else "") for b in bad))
    if any(CONFIGS[n][0] in ("compact", "template", "ptc", "hybrid") or CONFIGS[n][1].get("hints") == "planner"
           for n in names):
        from ..llm import LLMClient
        from ..tools.toolkit import Toolkit

        m = model or config.SPARQL_MODEL
        wllm = LLMClient(settings, {"sparql": {"provider": "ollama", "model": m, "json": True},
                                    "planner": {"provider": "ollama", "model": m, "json": True}})
        tk = Toolkit(settings, llm=wllm)

    def raw_select(query: str) -> list[dict]:
        """Rows with full IRIs from ffonto-v2's endpoint (for building the catalog)."""
        import requests

        r = requests.post(f"{config.GRAPHDB_URL}/repositories/{config.GRAPHDB_REPO}", data={"query": query},
                          headers={"Accept": "application/sparql-results+json"}, timeout=60)
        r.raise_for_status()
        return [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]

    def run_like_plus(query: str) -> dict:
        """Execute exactly as the ffonto-v2 configurations do: same endpoint, same safety step, same row
        format (shortened IRIs, display strings), so result P/R/F1 compare like with like."""
        try:
            q = kgm.make_safe(query)
        except kgm.KGError as e:
            return {"ok": False, "errors": [str(e)], "rows": [], "sparql": query}
        return select_bounded(q)

    def select_bounded(q: str) -> dict:
        """kgm.select with a server-side time limit: GraphDB stops the query itself (the plain client timeout
        leaves it running and slows every later query). Same row format as kgm.select."""
        import requests

        url = f"{config.GRAPHDB_URL}/repositories/{config.GRAPHDB_REPO}"
        try:
            r = requests.post(url, data={"query": q, "timeout": str(QUERY_TIMEOUT)}, timeout=QUERY_TIMEOUT + 15,
                              headers={"Accept": "application/sparql-results+json"})
        except requests.RequestException as e:
            return {"ok": False, "errors": [f"timeout: no answer from GraphDB in {QUERY_TIMEOUT + 15}s ({e})"],
                    "rows": [], "sparql": q}
        if r.status_code >= 300:
            slow = "too long" in r.text.lower() or "timeout" in r.text.lower() or r.status_code == 503
            return {"ok": False, "rows": [], "sparql": q, "errors": [
                f"timeout: query stopped after {QUERY_TIMEOUT}s (too expensive)" if slow
                else f"GraphDB error {r.status_code}: {r.text[:300]}"]}
        data = r.json()
        if "boolean" in data:
            return {"ok": True, "rows": [{"answer": str(data["boolean"])}], "sparql": q}
        cols = data["head"]["vars"]
        rows = [{c: (kgm.short(b[c]["value"]) if b[c]["type"] == "uri" else b[c]["value"]) if c in b else ""
                 for c in cols} for b in data["results"]["bindings"]]
        return {"ok": True, "rows": rows, "sparql": q}

    graph = None
    library = {}
    link_idx = (None, None)
    if any(CONFIGS[n][0] in ("ptc", "hybrid") for n in names):
        from ..kg.ptc_engine import load_plan_library
        from ..kg.schema_graph import SchemaGraph

        library = load_plan_library(settings.root / "eval" / "ptc_roundtrip.yaml")
        log(f"plan library: {len(library)} tested plans")
        from ..kg.ptc_engine import term_notes

        try:                                   # a broken notes file would make EVERY PtC question fail silently
            log(f"term notes: {len(term_notes())} (eval/ptc_term_notes.yaml)")
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"eval/ptc_term_notes.yaml cannot be read ({e.__class__.__name__}: {str(e)[:200]}).\n"
                             'Every note must look like:  ffonto:term: "one line in double quotes"')

        sg = tk.kg_schema_graph(select=raw_select)
        graph = (SchemaGraph.from_dict(sg), sg["prefixes"])
        log(f"schema graph: {sg['stats']}")
    if any(CONFIGS[n][0] in ("compact", "ptc", "hybrid") for n in names):  # noqa: E501 (hybrid may use compact)
        from ..kg.t2s_compact import Catalog

        # Part A asks about stored records: catalog from the same repository as plus and gold, core CQs only
        cat = Catalog.from_dict(tk.kg_schema_catalog(select=raw_select, live=False))
        st = cat.stats()
        log(f"catalog: {st}")
        if graph is not None:                     # PtC linking version 2: concepts by meaning, stored names
            from ..kg.linking import ConceptIndex, ValueIndex, ollama_embedder
            from ..kg.schema_graph import Shortener

            em = getattr(config, "EMBED_MODEL", "bge-m3")
            link_idx = (ConceptIndex.build(cat, Shortener(graph[1]), ollama_embedder(config.OLLAMA_URL, em)),
                        ValueIndex.build(raw_select, graph[0], Shortener(graph[1])))
            link_idx[0].min_sim = float(settings.get("ptc.concept_min_sim", 0.65))
            log(f"linking v2: {len(link_idx[0].ids)} concepts embedded ({em}) · stored names: "
                + ", ".join(f"{a} {len(v)}" for a, v in link_idx[1].values.items()))
        if not st["cards"].get("class") or not st["cards"].get("prop"):
            raise SystemExit(f"compact: no class/property cards were read from {config.GRAPHDB_REPO} "
                             f"(graphs {settings.graph('ontology')}, {settings.graph('vocab')}) - check the "
                             f"ontology.graphs names in config/settings.yaml")
    if "template_planner" in names or any(CONFIGS[n][1].get("hints") == "planner" or CONFIGS[n][0] == "hybrid"
                                          for n in names):
        from ..agents.planner import Planner
        from ..kg.cq import CQCatalog
        from .harness import apply_planner_options

        apply_planner_options(settings, str(pool_dataset), example_pool, k, hints)
        planner = Planner(wllm, CQCatalog.load(settings), settings, br)

    planner_cache: dict[str, tuple] = {}

    def planner_choice(it: dict, rec) -> tuple:
        """The planner's CQ for this question (one LLM call per question, shared by every configuration)."""
        import asyncio

        key = str(it.get("id") or it["question"])
        if key not in planner_cache:
            from ..agents.state import Request
            from ..llm import start_call_log

            log_ = start_call_log()
            cls = asyncio.run(planner.classify(Request(it["question"], record=rec["iri"] if rec else None)))
            planner_cache[key] = (cls.get("cq"), max((c.prompt_tokens or 0 for c in log_), default=None))
        return planner_cache[key]

    def hints_for(opt: dict, it: dict, rec, hs: list[str]) -> list[str]:
        first = None
        if opt.get("hints") == "planner":
            first = planner_choice(it, rec)[0]
        elif opt.get("hints") == "oracle":
            first = it["gold_cq"]
        if not first or first not in cqs.REGISTRY:
            return hs
        return ([first] + [h for h in hs if h != first])[:hints]

    def run_one(name: str, it: dict, rec, day, hs: list[str]) -> dict:
        import asyncio

        kind, opt = CONFIGS[name]
        hs = hints_for(opt, it, rec, hs)
        if kind == "hybrid" and opt.get("v2"):
            cq0, actual = planner_choice(it, rec)
            pc = opt.get("ptc_config", "ptc")
            if not cq0 or cq0 not in cqs.REGISTRY:          # the planner says no tested query fits
                o = run_one(pc, it, rec, day, hs)
                ok_ = nvals(o.get("rows") or []) > 0
                return {**o, "mode_used": "ptc-direct" if ok_ else "nothing", "cq_used": None,
                        **({} if ok_ else {"rows": []})}
            res = cqs.run_cq(cq0, record=rec["iri"] if rec else None, date=day)
            rows0 = res.get("rows") or []
            cq_out = {"sparql": res.get("query"), "rows": rows0, "error": None, "cq_used": cq0, "mode_used": "cq",
                      "prompt_tokens_actual": actual}
            if nvals(rows0) > 0:
                if opt.get("shape", True) and len(rows0) > 1 and AGG_CUE.search(it["question"]):
                    o = run_one(pc, it, rec, day, hs)
                    if nvals(o.get("rows") or []) > 0:
                        return {**o, "mode_used": "ptc-shape", "cq_used": None}
                return cq_out
            if opt.get("trust_empty") and not res.get("error"):   # the chosen CQ ran and found nothing: "nothing"
                return {**cq_out, "rows": rows0, "mode_used": "cq (nothing found)"}
            for cq in [c for c in hs if c != cq0 and c in cqs.REGISTRY][: opt.get("cascade", 2)]:
                res = cqs.run_cq(cq, record=rec["iri"] if rec else None, date=day)
                if nvals(res.get("rows") or []) > 0:
                    return {**cq_out, "sparql": res.get("query"), "rows": res.get("rows") or [], "cq_used": cq,
                            "mode_used": "cq-cascade"}
            o = run_one(pc, it, rec, day, hs)
            if nvals(o.get("rows") or []) > 0:
                return {**o, "mode_used": "ptc-fallback", "cq_used": None}
            return {**cq_out, "rows": [], "mode_used": "nothing"}
        if kind == "hybrid":
            cq0, actual = planner_choice(it, rec)
            order = [c for c in dict.fromkeys([cq0, *hs]) if c and c in cqs.REGISTRY][: 1 + opt.get("cascade", 2)]
            last = None
            for j, cq in enumerate(order):
                res = cqs.run_cq(cq, record=rec["iri"] if rec else None, date=day)
                last = res.get("query")
                if nvals(res.get("rows") or []) > 0:       # execution-guided: the CQ has values here
                    return {"sparql": last, "rows": res.get("rows") or [], "error": None, "cq_used": cq,
                            "mode_used": "cq" if j == 0 else "cq-cascade", "prompt_tokens_actual": actual}
            if opt.get("ptc", True):
                o = run_one("ptc-exemplar", it, rec, day, hs)
                if nvals(o.get("rows") or []) > 0:
                    return {**o, "mode_used": "ptc-fallback", "cq_used": None}
            return {"sparql": last, "rows": [], "error": None, "cq_used": cq0, "mode_used": "nothing",
                    "prompt_tokens_actual": actual}
        if kind == "template":
            cq = hs[0] if (name == "template_retrieval" and hs) else None
            actual = None
            if name == "template_planner":
                cq, actual = planner_choice(it, rec)
            if not cq or cq not in cqs.REGISTRY:
                return {"sparql": None, "rows": [], "error": f"no core CQ chosen ({cq})", "cq_used": cq,
                        "prompt_tokens_actual": actual}
            res = cqs.run_cq(cq, record=rec["iri"] if rec else None, date=day)
            return {"sparql": res.get("query"), "rows": res.get("rows") or [], "error": None, "cq_used": cq,
                    "prompt_tokens_actual": actual}
        if kind == "compact":
            from ..kg.t2s_compact import generate

            async def chat(system, user):
                return await wllm.chat_json("sparql", system, user)

            from ..llm import start_call_log

            log_ = start_call_log()
            out = asyncio.run(generate(it["question"], cat, chat, run_like_plus,
                                       {"record": rec["iri"] if rec else None, "date": day}, hints=hs,
                                       intent=None, mode=opt["mode"], context_window=window,
                                       budget_share=share))
            st = out.get("prompt_stats") or {}
            return {"sparql": out.get("sparql"), "rows": out.get("rows") or [],
                    "error": None if out.get("ok") else "; ".join(out.get("problems") or [])[:200],
                    "prompt_tokens": st.get("est_tokens"), "attempts": len(out.get("attempts") or []),
                    "mode_used": out.get("mode_used"),
                    "prompt_tokens_actual": max((c.prompt_tokens or 0 for c in log_), default=None)}
        if kind == "ptc":
            from ..kg.ptc_engine import client_chat, generate as ptc_generate, ollama_chat

            m = model or config.SPARQL_MODEL
            chat = (ollama_chat(getattr(config, "OLLAMA_URL", "http://localhost:11434"), m, num_ctx=window)
                    if opt.get("constrained", True) else client_chat(wllm, "sparql"))
            from ..llm import start_call_log

            from ..kg.ptc_engine import exemplars_for

            log_ = start_call_log()
            if opt.get("loo"):                       # withhold the gold CQ entirely (hint and plan)
                hs = [h for h in hs if h != it["gold_cq"]]
            exs = exemplars_for(hs, library, cat, n=2) if opt.get("exemplars") else None
            out = asyncio.run(ptc_generate(it["question"], cat, graph[0], graph[1], chat, run_like_plus,
                                           {"record": rec["iri"] if rec else None, "date": day}, hints=hs,
                                           k=opt.get("k", 3), context_window=window, budget_share=share,
                                           max_repairs=opt.get("repairs", 1), use_contract=opt.get("contract", True),
                                           exemplars=exs,
                                           concept_index=link_idx[0] if opt.get("link2", True) else None,
                                           value_index=link_idx[1] if opt.get("link2", True) else None))
            atts = out.get("attempts") or []
            used = [a.get("usage") or {} for a in atts]
            st = out.get("prompt_stats") or {}
            return {"sparql": out.get("sparql"), "rows": out.get("rows") or [],
                    "error": None if out.get("ok") else ("abstained: " + "; ".join(out.get("problems") or []))[:200],
                    "prompt_tokens": st.get("est_tokens"), "attempts": len(atts), "mode_used": out.get("mode_used"),
                    "abstained": bool(out.get("abstained")), "plan": out.get("plan"),
                    "attempt_plans": [a.get("plan") for a in atts],
                    "selected_rank": out.get("selected_rank"), "exemplars": out.get("exemplars"),
                    "constrained": any(a.get("constrained") for a in atts),
                    "prompt_tokens_actual": max([u.get("prompt_tokens") or 0 for u in used] +
                                                [c.prompt_tokens or 0 for c in log_], default=None) or None}
        captured.clear()
        q, cols, rws, _ = pipeline.text_to_sparql(it["question"], rec["iri"] if rec else None,
                                                  [] if name == "zero_shot" else hs, date=day, event=None, mode=kind)
        return {"sparql": q, "rows": rws, "error": None,
                "prompt_tokens": int(max(captured) / 3.0) if captured else None, "attempts": len(captured)}

    out_dir = settings.root / settings.get("paths.runs_dir", "runs") / f"{datetime.now():%Y%m%d_%H%M%S}_t2s_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}
    try:
        with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
            if orig_chat is not None:
                llm_mod.chat_json = counting_chat
            for name in names:
                kind, off = CONFIGS[name]
                for fl in FLAGS:
                    setattr(config, fl, saved[fl] if kind != "plus" or fl not in off else off[fl])
                rows = []
                for i, (it, rec, day, gold, hs) in enumerate(prepared, 1):
                    t0 = time.perf_counter()
                    try:
                        o = run_one(name, it, rec, day, hs)
                        q, rws, err = o["sparql"], o["rows"], o["error"]
                    except Exception as ex:  # noqa: BLE001
                        o, q, rws, err = {}, None, [], f"{ex.__class__.__name__}: {str(ex)[:200]}"
                    pt = o.get("prompt_tokens")
                    try:
                        used_hs = hints_for(CONFIGS[name][1], it, rec, hs)
                    except Exception:  # noqa: BLE001 - planner call failed: report the retrieval hints
                        used_hs = hs
                    r = {"config": name, "id": it["id"], "gold_cq": it["gold_cq"], "hints": used_hs,
                         "hint_hit": it["gold_cq"] in used_hs, "exec_ok": err is None and q is not None,
                         "non_empty": bool(rws), "n_rows": len(rws), "error": err, "sparql": q,
                         "seconds": round(time.perf_counter() - t0, 2), "prompt_tokens": pt,
                         "prompt_share": round(pt / window, 3) if pt else None, "attempts": o.get("attempts"),
                         "cq_used": o.get("cq_used"), "mode_used": o.get("mode_used"),
                         "prompt_tokens_actual": o.get("prompt_tokens_actual"),
                         **{x: o.get(x) for x in ("abstained", "plan", "selected_rank", "constrained", "exemplars",
                                                "attempt_plans")
                            if x in o}}
                    if o.get("exemplars") is not None:
                        r["exemplar_hit"] = it["gold_cq"] in (o.get("exemplars") or [])
                    r["answerable"] = answerable[id(it)]
                    if it.get("gold_sparql"):
                        r.update(family=it.get("family"), coverage=it.get("coverage"),
                                 design="unseen family" if it.get("unseen") else "design family")
                    r["pred_values"] = nvals(rws)
                    if gold is not None:
                        p, rc, f1 = M.result_set_prf(rws, gold)
                        r.update(result_P=p, result_R=rc, result_F1=f1, exact=f1 == 1.0)
                    rows.append(r)
                    f.write(json.dumps(r, default=str) + "\n")
                    if i % 25 == 0:
                        log(f"  {name}: {i}/{len(prepared)}")
                results[name] = rows
    finally:
        for fl, v in saved.items():
            setattr(config, fl, v)
        if orig_chat is not None:
            llm_mod.chat_json = orig_chat
    ctx_note = _ollama_context(getattr(config, "OLLAMA_URL", "http://localhost:11434"), config.SPARQL_MODEL)
    biggest = max((r.get("prompt_tokens_actual") or r.get("prompt_tokens") or 0
                   for rs in results.values() for r in rs), default=0)
    lines = [f"# Text-to-SPARQL step ablation", "",
             f"Ollama context window for {config.SPARQL_MODEL}: {ctx_note or 'unknown (model not loaded)'} · "
             f"largest prompt ≈ {biggest} tokens" + (
                 f"  \n**WARNING: prompts larger than the window were cut by Ollama; set OLLAMA_CONTEXT_LENGTH=8192 "
                 f"and rerun.**" if ctx_note and biggest > ctx_note else ""), "",
             f"{len(prepared)} Part A KG questions ({split}) with data in GraphDB · SPARQL model {config.SPARQL_MODEL} · "
             f"hints from {'dev-split' if allowed is not None else 'all'} examples (k={k}, {hints} hints) · "
             f"gold CQ among hints: {sum(1 for p in prepared if p[0]['gold_cq'] in p[4]) / len(prepared):.3f}", "",
             "| configuration | gold CQ in hints | exec rate | non-empty | result P | result R | result F1 | exact match | "
             "prompt tokens (mean / max) | share of window (max) | p50 s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in results.items():
        pts = [r.get("prompt_tokens") or r.get("prompt_tokens_actual") for r in rows
               if r.get("prompt_tokens") or r.get("prompt_tokens_actual")]
        ptxt = f"{statistics.mean(pts):.0f} / {max(pts)}" if pts else "0 (no LLM)" if CONFIGS[name][0] == "template" \
            and name == "template_retrieval" else "-"
        shr = f"{max(pts) / window:.0%}" if pts else "-"
        hh = "-" if CONFIGS[name][0] in ("template", "hybrid") or name == "zero_shot" else \
            f"{statistics.mean(float(r['hint_hit']) for r in rows):.2f}"
        lines.append(f"| {name} | {hh} | {_ci([float(r['exec_ok']) for r in rows])} | {_ci([float(r['non_empty']) for r in rows])} | "
                     f"{_ci([r.get('result_P') for r in rows])} | {_ci([r.get('result_R') for r in rows])} | "
                     f"{_ci([r.get('result_F1') for r in rows])} | "
                     f"{_ci([float(r['exact']) for r in rows if 'exact' in r])} | {ptxt} | {shr} | "
                     f"{statistics.median([r['seconds'] for r in rows]):.2f} |")
    crashed = {}
    for name, rs in results.items():           # questions where the method failed with an error (no query at all)
        bad = [r for r in rs if r.get("error") and not r.get("sparql") and not r.get("abstained")]
        if bad:
            crashed[name] = (len(bad), str(bad[0].get("error"))[:160])
    if crashed:
        lines += ["", "**Failed with an error (no query was produced; these count as declined below):**", ""]
        lines += [f"- {n}: {c}/{len(results[n])} questions, e.g. {e}" for n, (c, e) in crashed.items()]
    ans = {n: [r for r in rs if r.get("answerable")] for n, rs in results.items()}
    una = {n: [r for r in rs if not r.get("answerable")] for n, rs in results.items()}
    n_ans = len(next(iter(ans.values()), []))
    if any(una.values()):
        lines += ["", f"**Read the table above with care:** {len(next(iter(una.values())))} of {len(prepared)} gold "
                      "answers are empty here, and result F1 counts empty-vs-empty as a perfect match. Use the two "
                      "tables below.", ""]
    lines += ["", f"## Answerable questions (the gold answer has values): n = {n_ans}", "",
              "| configuration | exec rate | returned values | result P | result R | result F1 | exact match |",
              "|---|---|---|---|---|---|---|"]
    for name, rows in ans.items():
        if rows:
            lines.append(f"| {name} | {_ci([float(r['exec_ok']) for r in rows])} | "
                         f"{_ci([float(r['pred_values'] > 0) for r in rows])} | {_ci([r.get('result_P') for r in rows])} | "
                         f"{_ci([r.get('result_R') for r in rows])} | {_ci([r.get('result_F1') for r in rows])} | "
                         f"{_ci([float(r['exact']) for r in rows if 'exact' in r])} |")
    if any(una.values()):
        lines += ["", f"## Unanswerable here (the gold answer is empty): n = {len(next(iter(una.values())))}", "",
                  "Correct behaviour is to return nothing (or to abstain).", "",
                  "| configuration | returned nothing / abstained (correct) | returned values (false answer) | "
                  "abstained |", "|---|---|---|---|"]
        for name, rows in una.items():
            if rows:
                lines.append(f"| {name} | {_ci([float(r['pred_values'] == 0) for r in rows])} | "
                             f"{_ci([float(r['pred_values'] > 0) for r in rows])} | "
                             f"{sum(bool(r.get('abstained')) for r in rows) / len(rows):.2f} |")
    if "plus" in results:
        base = {r["id"]: bool(r.get("exact")) for r in results["plus"]}
        lines += ["", "McNemar on exact match vs plus (the full method):", ""]
        for name, rows in results.items():
            if name == "plus":
                continue
            other = {r["id"]: bool(r.get("exact")) for r in rows}
            ks = sorted(set(base) & set(other))
            t = mcnemar([base[x] for x in ks], [other[x] for x in ks])
            lines.append(f"- {name}: plus-only exact {t['b']}, {name}-only exact {t['c']}, p = {t['p']:.4f}")
    if "template_planner" in results:
        base = {r["id"]: r.get("result_F1") or 0.0 for r in results["template_planner"]}
        ex_b = {r["id"]: bool(r.get("exact")) for r in results["template_planner"]}
        others = [n for n in results if n != "template_planner" and CONFIGS[n][0] in ("hybrid", "ptc")]
        if others:
            lines += ["", "Against template_planner (the CQ path alone), paired on the same questions:", ""]
        for name in others:
            rs = {r["id"]: r for r in results[name]}
            ks = sorted(set(base) & set(rs))
            d = [(rs[x].get("result_F1") or 0.0) - base[x] for x in ks]
            m, lo, hi = bootstrap_ci(d) if d else (0, 0, 0)
            t = mcnemar([ex_b[x] for x in ks], [bool(rs[x].get("exact")) for x in ks])
            lines.append(f"- {name}: ΔF1 {m:+.3f} [{lo:+.3f}, {hi:+.3f}] · exact: template-only {t['b']}, "
                         f"{name}-only {t['c']}, McNemar p = {t['p']:.4f}")
    ptc_rows = {n: rs for n, rs in results.items() if CONFIGS[n][0] == "ptc"}
    if ptc_rows:
        lines += ["", "Plan-then-Compile details:", "",
                  "| configuration | abstained | answered & non-empty | repaired | selected candidate > 1 | "
                  "constrained decoding |", "|---|---|---|---|---|---|"]
        for n, rs in ptc_rows.items():
            k_ = len(rs) or 1
            lines.append(f"| {n} | {sum(bool(r.get('abstained')) for r in rs) / k_:.2f} | "
                         f"{sum(r['non_empty'] for r in rs) / k_:.2f} | "
                         f"{sum(str(r.get('mode_used')).endswith('repair') for r in rs) / k_:.2f} | "
                         f"{sum((r.get('selected_rank') or 1) > 1 for r in rs) / k_:.2f} | "
                         f"{sum(bool(r.get('constrained')) for r in rs) / k_:.2f} |")
    if ooc:
        lines += ["", "## Out-of-catalogue questions: what each method does", "",
                  "No tested CQ gives these answers (checked against every CQ in the same context). correct = "
                  "result F1 >= 0.5; wrong answer = values returned with F1 < 0.5 (a confident wrong answer); "
                  "declined = nothing returned (abstained or empty). Declining is safe but not correct.", "",
                  "| configuration | correct | wrong answer | declined | result F1 | exact |", "|---|---|---|---|---|---|"]
        for name, rs in results.items():
            rs = [r for r in rs if r.get("answerable")]
            if not rs:
                continue
            ok_ = [float((r.get("result_F1") or 0) >= 0.5) for r in rs]
            wrong = [float(r["pred_values"] > 0 and (r.get("result_F1") or 0) < 0.5) for r in rs]
            dec = [float(r["pred_values"] == 0) for r in rs]
            lines.append(f"| {name} | {_ci(ok_)} | {_ci(wrong)} | {_ci(dec)} | {_ci([r.get('result_F1') for r in rs])} | "
                         f"{_ci([float(r['exact']) for r in rs if 'exact' in r])} |")
        for key, title in (("design", "families used in design vs never seen"), ("coverage", "coverage tag"),
                           ("family", "question family")):
            groups = sorted({r.get(key) for rs in results.values() for r in rs if r.get(key)})
            if not groups:
                continue
            lines += ["", f"Result F1 by {title} (n per group in brackets):", "",
                      "| configuration | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
            for name, rs in results.items():
                cells = []
                for gname in groups:
                    sub = [r.get("result_F1") or 0 for r in rs if r.get(key) == gname]
                    cells.append(f"{statistics.mean(sub):.2f} ({len(sub)})" if sub else "-")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
    ex_rows = {n: rs for n, rs in results.items() if CONFIGS[n][0] == "ptc" and any("exemplar_hit" in r for r in rs)}
    if ex_rows:
        lines += ["", "Plan exemplars: share of questions whose gold CQ's plan was shown (0 by design for -loo; "
                      "CQs outside the PtC fragment have no plan):", ""]
        lines += [f"- {n}: {sum(bool(r.get('exemplar_hit')) for r in rs) / (len(rs) or 1):.2f}"
                  for n, rs in ex_rows.items()]
    hy = {n: rs for n, rs in results.items() if CONFIGS[n][0] == "hybrid"}
    if hy:
        lines += ["", "Hybrid routing (which step produced the answer) and result F1 per step:", "",
                  "| configuration | planner's CQ | planner's CQ, nothing found | next retrieved CQ | PtC (no CQ fits) | "
                  "PtC (answer type) | PtC fallback | nothing |", "|---|---|---|---|---|---|---|---|"]
        for n, rs in hy.items():
            cell = []
            for mode in ("cq", "cq (nothing found)", "cq-cascade", "ptc-direct", "ptc-shape", "ptc-fallback", "nothing"):
                sub = [r for r in rs if r.get("mode_used") == mode]
                f1 = statistics.mean([r.get("result_F1") or 0 for r in sub]) if sub else 0
                cell.append(f"{len(sub) / (len(rs) or 1):.2f} (F1 {f1:.2f})" if sub else "0")
            lines.append(f"| {n} | " + " | ".join(cell) + " |")
    act = [(r["prompt_tokens"], r["prompt_tokens_actual"]) for rs in results.values() for r in rs
           if r.get("prompt_tokens") and r.get("prompt_tokens_actual")]
    if act:
        ratio = statistics.mean(a / e for e, a in act)
        lines += ["", f"Token estimator check (compact runs): Ollama's real prompt count = {ratio:.2f} × the estimate "
                      f"(n = {len(act)}); below 1 means the estimate is on the safe side."]
    lines += ["", "A step matters when switching it off lowers result F1 / exact match. zero_shot vs naive is the effect "
                  "of retrieved examples (prompting with retrieval); naive vs plus is the effect of the four plus steps "
                  "together; hint_hit is how often retrieval found the right CQ at all."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir
