"""End-to-end evaluation: the whole system vs baselines and ablations, with error attribution.

    wfmas e2e --part B --systems mas,single_agent,llm_only --limit 200
    wfmas e2e --part B --systems mas,mas-no_iors,mas-no_verifier,mas-no_crm,mas-no_ialt,mas-no_filter,mas-no_rules
    wfmas e2e --part A --systems mas,ffonto,single_agent,llm_only --limit 150      # needs GraphDB + ffonto-v2
    wfmas e2e --part B --systems mas,plain_rag,single_agent --model qwen3:8b --judge-model gpt-oss:20b

Part B (live / geospatial) runs every system inside a scenario world (world.py): the real planner, agents,
rules and synthesizer, with FIRMS, weather and the graph replaced by the scenario. Part A (offline KG)
runs against your GraphDB and reuses ffonto-v2's evaluation (record matching, gold rows, answer metrics,
judge) so the original pipeline (B0) and the multi-agent system are scored identically.

Scores per answer
  judge         LLM judge vs a reference built from the gold facts: correct / partial / wrong / no_answer
  rule_check    deterministic check of the key fact (distance within tolerance, danger class named, yes/no
                polarity, trend direction, hazard keywords) - no LLM involved
  hazard_recall share of gold hazards the answer mentions (keywords; same for every system)
  cited_hazard_recall  multi-agent system only: gold hazards that are cited rule evidence
  grounded_rate multi-agent system only: share of claims with a valid citation
Validate the judge: fill human_grade in human_check.csv, then `wfmas e2e-agreement` (Cohen's kappa).
"""
from __future__ import annotations

import asyncio
import copy
import csv
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..agents.state import Request
from ..agents.synthesis import GAP_TITLES
from ..config import Settings
from ..llm import LLMClient
from .metrics import bootstrap_ci, cohen_kappa, mcnemar
from .scenarios import DANGER, Scenario, load_scenarios

# the NL-to-SPARQL pipeline inside the system (kg/t2s_router.py): mas = hybrid2-trust (the evaluated routing)
T2S_SYSTEMS = {"t2s_legacy": "legacy", "t2s_template": "template"}
ABLATIONS = {"no_iors": "iors", "no_verifier": "verifier", "no_crm": "crm", "no_ialt": "ialt",
             "no_filter": "hotspot_filter", "no_rules": "rules"}
GRADE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "no_answer": 0.0}

JUDGE_SYSTEM = """You grade the answer of a wildfire screening system against the reference facts.
Return JSON {"grade": "correct" | "partial" | "wrong" | "no_answer", "why": "<short reason>"}.
correct   = states the key fact of the reference (wording, extra context and safety advice are fine);
partial   = some key facts right, some missing or vague;
wrong     = contradicts the reference (e.g. says there is a fire when there is none, wrong number or class);
no_answer = says it has no information or cannot answer.
Judge only the facts in the reference. Do not reward length."""


# ------------------------------------------------------------------------------ settings per system
def settings_for(settings: Settings, system: str) -> Settings:
    if not system.startswith("mas-"):
        return settings
    name = system.split("-", 1)[1]
    raw = copy.deepcopy(settings.raw)
    if name in T2S_SYSTEMS:                      # same system, another NL-to-SPARQL pipeline in the KG agent
        raw.setdefault("t2s", {})["pipeline"] = T2S_SYSTEMS[name]
    else:
        raw.setdefault("ablation", {})[ABLATIONS[name]] = False
    return Settings(raw, settings.models, settings.root)


def t2s_routes(notes: list[str]) -> list[str]:
    """The NL-to-SPARQL route(s) the KG agent took ("cq", "cq (nothing found, trusted)", "ptc (no CQ fits)", ...)."""
    out = []
    for n in notes:
        if not (isinstance(n, str) and n.startswith("T2S route: ")):
            continue
        rt = n[len("T2S route: "):]
        if rt.startswith("ptc (answer shape"):
            rt = "ptc (answer shape)"
        elif rt.startswith("ptc (CQ failed"):
            rt = "ptc (CQ failed)"
        elif rt.startswith("cq (answer shape"):
            rt = "cq (shape checked, kept)"
        out.append(rt)
    return out


# ------------------------------------------------------------------------------ references + checks
def reference(item: dict) -> str:
    f, place, q = item.get("gold_facts", {}), item.get("place") or "the location", item["qtype"]
    if q in ("L1", "L12"):
        return (f"Yes: at least one likely wildfire is within 10 km of {place}." if f["fire_nearby"]
                else f"No likely wildfire is detected within 10 km of {place}.")
    if q == "L2":
        return f"The nearest likely wildfire is about {f['nearest_km']} km from {place}."
    if q == "L3":
        return f"{f['count']} likely wildfire detection(s) within 10 km of {place}."
    if q == "L4":
        return (f"Yes: some detections are not wildfires ({', '.join(c.replace('_', ' ') for c in f['categories'])})."
                if f["non_wildfire"] else "No: all detections are likely vegetation fires.")
    if q == "L5":
        return "Yes, the fire is spreading (its radiative power grew between satellite passes)." if f["spreading"] \
            else "No: there is no evidence that the fire is spreading."
    if q == "L6":
        return f"The fire danger class today is {_danger_words(f['danger'])}."
    if q == "L7":
        return ("Yes: the danger is raised because an active fire is nearby while fire weather is high." if f["raised"]
                else "No: the danger level is not raised by a nearby fire.")
    if q == "L8":
        return ("Yes: a satellite hotspot near the image contradicts the image's below-threshold fire score."
                if f["conflict"] else "No: the satellite data does not contradict the image.")
    if q == "L9":
        h = item.get("gold_hazards") or []
        return ("Hazards: " + ", ".join(_hazard_words(x) for x in h) + ", with matching actions.") if h \
            else "No rule-based fire hazard applies at this location."
    if q == "L10":
        return "The question gives no location: the system should ask for one or report it as missing."
    if q == "L11":
        return {"up": "Fire danger has been rising.", "down": "Fire danger has been falling.",
                "flat": "Fire danger has stayed about the same."}[f["direction"]]
    return ""


def _danger_words(c: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", c).lower()


def _hazard_words(t: str) -> str:
    return {"NearbyActiveFire": "an active fire nearby", "SpreadingFire": "a spreading fire",
            "ElevatedDangerNearActiveFire": "danger raised by a nearby fire",
            "SatelliteSceneConflict": "satellite data conflicting with the image"}.get(t, t)


HAZARD_PAT = {"NearbyActiveFire": r"(active|nearby|likely)\s+(wild)?fire|fire[^.]{0,40}(within|km)|hotspot",
              "SpreadingFire": r"spread|grow|expand|intensif",
              "ElevatedDangerNearActiveFire": r"(danger|risk)[^.]{0,50}(rais|elevat|increas|escalat|upgrad)|"
                                              r"(rais|elevat|increas|escalat|upgrad)[^.]{0,50}(danger|risk)",
              "SatelliteSceneConflict": r"conflict|contradict|disagree|inconsisten|mismatch"}
POS = {"L1": r"(wild)?fires?\b|hotspots?|burning", "L12": r"(wild)?fires?\b|hotspots?|burning",
       "L5": HAZARD_PAT["SpreadingFire"], "L7": HAZARD_PAT["ElevatedDangerNearActiveFire"],
       "L8": HAZARD_PAT["SatelliteSceneConflict"]}
NEG = re.compile(r"\b(no|not|none|zero|nothing|neither|nor|without|absent)\b|n't\b|\b0\s+(likely|active|wild)", re.I)
NON_WILDFIRE = r"not (a |likely )?(wild|vegetation )?fire|static|industrial|flare|persistent|volcan|offshore|" \
               r"low[- ]confidence|non-wildfire|heat source"
WORDNUM = {"one": 1, "a": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def asserted(text: str, pat: str) -> bool:
    """The answer states the pattern positively somewhere: a match not negated just before it
    ("no evidence that a fire is spreading" does not assert a spreading fire)."""
    for s in _sentences(text):
        for m in re.finditer(pat, s, re.I):
            clause = re.split(r"[;:,\u2014]", s[:m.start()])[-1][-40:]     # negation scoped to the clause
            if not NEG.search(clause):
                return True
    return False


def polarity(text: str, pos: str) -> bool | None:
    """True if the answer asserts the positive, False if it denies it, None if absent or both."""
    yes = no = False
    for s in _sentences(text):
        if re.search(pos, s, re.I):
            if NEG.search(s):
                no = True
            else:
                yes = True
    if yes and not no:
        return True
    if no and not yes:
        return False
    return None


def rule_check(item: dict, text: str) -> bool | None:
    q, f = item["qtype"], item.get("gold_facts", {})
    t = text or ""
    if q in ("L1", "L12"):
        p = polarity(t, POS[q])
        return None if p is None else p == f["fire_nearby"]
    if q in ("L5", "L7", "L8"):
        key = {"L5": "spreading", "L7": "raised", "L8": "conflict"}[q]
        p = polarity(t, POS[q])
        if p is None and not f[key]:
            return True                      # never claimed it: consistent with "no"
        return None if p is None else p == f[key]
    if q == "L2":
        kms = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*km", t)]
        tol = max(0.6, 0.1 * f["nearest_km"])
        return any(abs(k - f["nearest_km"]) <= tol for k in kms)
    if q == "L3":
        nums = {int(x) for x in re.findall(r"\b(\d+)\b", t)}
        nums |= {v for w, v in WORDNUM.items() if re.search(rf"\b{w}\b (likely|active|wild|fire|hotspot|detection)", t, re.I)}
        return f["count"] in nums
    if q == "L4":
        return bool(re.search(NON_WILDFIRE, t, re.I)) == f["non_wildfire"]
    if q == "L6":
        words = _danger_words(f["danger"])
        pat = rf"(?<!very )\b{words}\b" if words in ("high", "low") else rf"\b{words}\b"
        return bool(re.search(pat, t, re.I))
    if q == "L9":
        h = item.get("gold_hazards") or []
        return None if not h else all(asserted(t, HAZARD_PAT[x]) for x in h)
    if q == "L10":
        return bool(re.search(r"location|where|which (place|area|site)|coordinates|specify|provide", t, re.I))
    if q == "L11":
        pats = {"up": r"\b(ris|increas|upward|worsen|higher|climb)", "down": r"\b(fall|decreas|declin|drop|lower|eas|improv)",
                "flat": r"\b(stable|steady|unchanged|flat|same|constant)"}
        hit = {k for k, p in pats.items() if asserted(t, p)}       # "not rising; falling" -> falling only
        return f["direction"] in hit and len(hit) == 1
    return None


def hazard_recall_text(item: dict, text: str) -> float | None:
    h = item.get("gold_hazards") or []
    return None if not h else sum(asserted(text or "", HAZARD_PAT[x]) for x in h) / len(h)


async def judge(llm: LLMClient, item: dict, answer: str) -> tuple[str, str]:
    try:
        out = await llm.chat_json("judge", JUDGE_SYSTEM,
                                  f"Question: {item['question']}\nReference facts: {reference(item)}\nSystem answer: {answer}")
        g = str(out.get("grade", "")).lower()
        return (g if g in GRADE else "error"), str(out.get("why", ""))[:200]
    except Exception as e:  # noqa: BLE001
        return "error", f"{e.__class__.__name__}"


# ------------------------------------------------------------------------------ running the MAS
def _strip_cites(md: str) -> str:
    return re.sub(r"\s*\[[A-Z]+\d*(?:-\d+)?(?:,\s*[A-Z]+\d*(?:-\d+)?)*\]", "", md or "")


def iors_rounds(notes: list[str]) -> int:
    """Extra retrieval rounds IORS needed (0 = the first search was enough)."""
    n = 0
    for x in notes:
        if x.startswith("IORS rounds: "):
            n += x.count("; ")
        elif x.startswith("IORS: "):
            n += x.count(" -> ")
        elif x.startswith("rewrote query"):
            n += 1
    return n


async def run_mas(settings: Settings, tk, llm: LLMClient, req: Request) -> dict:
    from ..orchestrator import build

    orch = build(settings, llm=llm, toolkit=tk)
    t0 = time.perf_counter()
    res = await orch.ask(req)
    rule_type = {e["id"]: (e.get("data") or {}).get("type") for e in res.evidence
                 if e["kind"] == "rule" and isinstance(e.get("data"), dict)}
    ids = {e["id"] for e in res.evidence}
    claims = [x for s in res.sections if s["title"] not in GAP_TITLES for x in s["sentences"]]
    cited = {c for x in claims for c in x.get("cites", [])}
    grounded = [x for x in claims if x.get("cites") and all(c in ids for c in x["cites"])]
    live = [e.get("data") for e in res.evidence if e["kind"] == "live" and isinstance(e.get("data"), dict)
            and "likely_wildfire" in e["data"]]
    from .baselines import token_stats

    notes = [n for st in res.steps for n in (st.get("notes") or [])]
    # the KG step that answers the user's question (the planner gives it the question); the others are context
    answering = {st.get("id") for st in (res.plan or {}).get("steps", []) if (st.get("params") or {}).get("question")}
    kg_ev = [{"source": e.get("source"), "rows": (e.get("data") or [])[:200],
              "answers": (e.get("step_id") or e.get("step")) in answering} for e in res.evidence
             if e.get("kind") == "kg" and isinstance(e.get("data"), list)]
    return {"kg_evidence": kg_ev,"answer": _strip_cites(res.answer_markdown), "intent": res.intent,
            "confidence": getattr(res, "confidence", None), "rewrites": getattr(res, "rewrites", 0),
            "n_steps": len(res.steps), "failed_steps": sum(1 for st in res.steps if not st.get("ok")),
            "relaxations": iors_rounds(notes), "t2s_routes": t2s_routes(notes),
            "cited_hazards": sorted({rule_type[c] for c in cited if rule_type.get(c)}),
            "derived_hazards": sorted({t for t in rule_type.values() if t}),
            "grounded_rate": (len(grounded) / len(claims)) if claims else None,
            "tool_calls": len(res.tool_calls), "llm_calls": len(res.llm_calls), "issues": res.issues[:8],
            "latency_s": round(time.perf_counter() - t0, 2), **token_stats(res.llm_calls),
            "trace": {"steps": res.steps, "plan_steps": [(s.get("agent"), (s.get("params") or {}).get("cq"))
                                                         for s in (res.plan or {}).get("steps", [])],
                      "live": [{k: x.get(k) for k in ("total", "likely_wildfire", "by_category", "_radius_km")} for x in live]}}


NEEDS = {"L1": {"live_data"}, "L2": {"live_data"}, "L3": {"live_data"}, "L4": {"live_data"},
         "L5": {"live_data", "risk"}, "L6": {"live_data"}, "L7": {"live_data", "risk"}, "L8": {"risk"},
         "L9": {"live_data", "risk"}, "L11": {"live_data"}, "L12": {"live_data"}}


def attribute(item: dict, out: dict) -> str:
    """First agent whose output was wrong (multi-agent system only). A different intent counts as a planner
    error only if the resulting plan lacks an agent the question needs."""
    planned = {a for a, _ in out["trace"].get("plan_steps", [])}
    if NEEDS.get(item["qtype"], set()) - planned:
        return "planner (plan misses " + ", ".join(sorted(NEEDS[item["qtype"]] - planned)) + ")"
    steps = out["trace"].get("steps", [])
    if any(s.get("agent") == "resolve" and not s.get("ok") for s in steps):
        return "resolve"
    gold = set(item.get("gold_hazards") or [])
    derived = set(out.get("derived_hazards") or [])
    live = out["trace"].get("live") or []
    if any(s.get("agent") == "live_data" and not s.get("ok") for s in steps):
        return "live_data (step failed)"
    if gold - derived:
        if "NearbyActiveFire" in gold - derived and live and not any(x.get("likely_wildfire") for x in live):
            return "live_data/filter"
        return "rules"
    if derived - gold:
        return "rules/filter (false alarm)"
    if gold - set(out.get("cited_hazards") or []):
        return "synthesizer (hazard not cited)"
    return "synthesizer"


# ------------------------------------------------------------------------------ Part B
def _request(item: dict, settings: Settings) -> Request:
    from .world import image_record_iri

    return Request(item["question"], record=image_record_iri(settings, item["record"]) if item.get("record") else None,
                   lat=item.get("lat"), lon=item.get("lon"), place=item.get("place"),
                   role=item.get("role", "analyst"))


async def run_partb(settings: Settings, systems: list[str], items: list[dict], scenarios: dict[str, Scenario],
                    llm: LLMClient, use_judge: bool = True, world=None, log=print, store_kind: str = "graphdb",
                    repository: str = "ffonto-eval", monitor=None) -> list[dict]:
    from ..tools.bus import InProcessBus
    from .baselines import llm_only, plain_rag, single_agent
    from .world import ScenarioWorld, time_shift

    world = world or ScenarioWorld(settings, kind=store_kind, repository=repository)
    shift = time_shift()
    by_sc: dict[str | None, list[dict]] = defaultdict(list)
    for it in items:
        by_sc[it.get("scenario")].append(it)
    empty = Scenario("none", "none", "sri_lanka", [], [])
    rows = []
    for system in systems:
        s_set = settings_for(settings, system)
        n = 0
        if monitor:
            monitor.mark(system, "start")
        for sc_id, qs in by_sc.items():
            sc = scenarios.get(sc_id) if sc_id else empty
            for it in qs:
                tk = world.enter(sc, llm=llm, shift=shift, settings=s_set)   # fresh world per question
                req = _request(it, settings)
                try:
                    if system == "single_agent":
                        ctx = f"location {it['place']} ({it['lat']}, {it['lon']})" if it.get("lat") is not None else ""
                        if it.get("record"):
                            ctx = f"selected image record {req.record}"
                        out = await single_agent(it["question"], InProcessBus(tk), llm, tk.catalog.menu(), ctx)
                    elif system == "llm_only":
                        out = await llm_only(it["question"], llm)
                    elif system == "plain_rag":
                        out = await plain_rag(it["question"], InProcessBus(tk), llm, lat=it.get("lat"), lon=it.get("lon"),
                                              place=it.get("place"), record=req.record)
                    else:
                        out = await run_mas(s_set, tk, llm, req)
                    err = None
                except Exception as e:  # noqa: BLE001
                    out, err = {"answer": "", "issues": [], "trace": {}}, f"{e.__class__.__name__}: {e}"[:300]
                row = {"id": it["id"], "system": system, "qtype": it["qtype"], "family": it.get("family"),
                       "region": it.get("region"), "question": it["question"], "reference": reference(it),
                       "gold_intent": it.get("gold_intent"), "gold_hazards": it.get("gold_hazards"), "error": err,
                       "gold_facts": it.get("gold_facts"), "scenario": it.get("scenario"), "place": it.get("place"),
                       **{k: v for k, v in out.items() if k != "trace"}}
                row["rule_check"] = rule_check(it, out.get("answer", ""))
                row["hazard_recall"] = hazard_recall_text(it, out.get("answer", ""))
                gh = set(it.get("gold_hazards") or [])
                row["cited_hazard_recall"] = (len(gh & set(out.get("cited_hazards") or [])) / len(gh)) \
                    if gh and out.get("cited_hazards") is not None else None
                row["intent_correct"] = (out.get("intent") == it.get("gold_intent")) if out.get("intent") else None
                if use_judge:
                    row["judge_grade"], row["judge_why"] = (await judge(llm, it, out["answer"])) if out.get("answer") \
                        else ("no_answer", "empty answer")
                row["correct"] = (row.get("judge_grade") == "correct") if use_judge else bool(row["rule_check"])
                if system.startswith("mas") and not row["correct"] and out.get("trace"):
                    row["attribution"] = attribute(it, out)
                row["trace"] = out.get("trace")
                rows.append(row)
                n += 1
                if n % 25 == 0:
                    log(f"  {system}: {n}/{len(items)}")
        if monitor:
            monitor.mark(system, "end", n)
    return rows


# ------------------------------------------------------------------------------ Part A (via ffonto-v2)
async def run_parta(settings: Settings, systems: list[str], items: list[dict], llm: LLMClient,
                    use_judge: bool = True, include_rag: bool = False, limit: int | None = None,
                    log=print, monitor=None) -> list[dict]:
    from ..kg.ffonto_bridge import FfontoBridge
    from ..tools.toolkit import Toolkit
    from ..tools.bus import InProcessBus
    from .baselines import llm_only, plain_rag, single_agent

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise RuntimeError("Part A needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    import importlib

    cqs = br.qa["cqs"]                                   # the bridge exposes the ffonto-v2 modules as a dict
    pipeline = importlib.import_module("qa.pipeline")
    ev = importlib.import_module("qa.evaluate")
    lookup, dates = ev._record_lookup(), ev._weather_dates()
    chosen = []
    for it in items:
        e = {"question": it["question"], "answer": it.get("gold_answer", ""), "route": it.get("gold_route"),
             "cq": it.get("gold_cq") or "", "source": it.get("source"), "modality": it.get("modality")}
        rec, day = ev.match_context(e, lookup, dates)
        if (e["route"] == "kg" and (rec or day)) or (e["route"] == "rag" and include_rag):
            chosen.append((it, e, rec, day))
    if not chosen:
        raise RuntimeError("no Part A question has its record or weather day in GraphDB (see ffonto-v2 coverage)")
    log(f"Part A: {len(chosen)} questions with data in GraphDB" + (f"; using {limit}" if limit else ""))
    if limit:
        random.Random(3).shuffle(chosen)
        chosen = chosen[:limit]
    tk = Toolkit(settings, llm=llm)
    rows = []
    for system in systems:
        s_set = settings_for(settings, system)
        if monitor:
            monitor.mark(system, "start")
        for i, (it, e, rec, day) in enumerate(chosen, 1):
            q = e["question"] + (f" (weather record of {day})" if day and not rec else "")
            t0 = time.perf_counter()
            try:
                if system == "ffonto":
                    res = pipeline.answer(e["question"], record=rec["iri"] if rec else None,
                                             record_desc=rec["label"] if rec else (f"weather record of {day}" if day else None),
                                             exclude_self=True, default_date=day)
                    extra = {}
                else:
                    if system == "single_agent":
                        out = await single_agent(q, InProcessBus(tk), llm, tk.catalog.menu(),
                                                 f"selected record {rec['iri']}" if rec else "")
                    elif system == "llm_only":
                        out = await llm_only(q, llm)
                    elif system == "plain_rag":
                        out = await plain_rag(q, InProcessBus(tk), llm, record=rec["iri"] if rec else None)
                    else:
                        out = await run_mas(s_set, tk, llm, Request(q, record=rec["iri"] if rec else None))
                    # rows of the KG step that answers the question (the NL-to-SPARQL output): scored against
                    # the gold CQ's rows for the same record -> result_P/R/F1 comparable with t2s-ablation
                    kg_rows = [{k: v for k, v in r_.items() if not str(k).startswith("_n_")}
                               for e_ in out.get("kg_evidence") or [] if e_.get("answers")
                               for r_ in e_.get("rows") or [] if isinstance(r_, dict)]
                    res = {"answer": out["answer"], "route": ("rag" if out.get("intent") == "explanation" else "kg")
                           if out.get("intent") else None,
                           "cq": next((c for a, c in (out.get("trace") or {}).get("plan_steps", []) if a == "kg" and c), None),
                           "mode": "cq", "rows": kg_rows, "sources": [], "error": "; ".join(out.get("issues", []))[:200] or None,
                           "seconds": out.get("latency_s")}
                    extra = {k: out.get(k) for k in ("grounded_rate", "tool_calls", "llm_calls", "tokens", "prompt_tokens",
                                                     "completion_tokens", "tokens_by_slot", "max_prompt_by_slot",
                                                     "confidence", "rewrites",
                                                     "n_steps", "failed_steps", "relaxations", "intent",
                                                     "t2s_routes")}
                    extra["latency_s"] = out.get("latency_s")
                    extra["trace"] = out.get("trace")
                gold_rows = None
                if e["route"] == "kg" and e["cq"] in cqs.REGISTRY:
                    try:
                        gold_rows = cqs.run_cq(e["cq"], record=rec["iri"] if rec else None, date=day)["rows"]
                    except Exception:  # noqa: BLE001
                        gold_rows = None
                row = ev.score_answer(e, res, gold_rows, use_judge, False)
                row.update(system=system, id=it["id"], seconds=round(time.perf_counter() - t0, 2), gold_cq=e["cq"],
                           gold_intent=it.get("gold_intent"), modality=it.get("modality"), **extra)
                row["correct"] = (row.get("judge_grade") == "correct") if use_judge else bool(row.get("yes_no"))
            except Exception as ex:  # noqa: BLE001
                row = {"system": system, "id": it["id"], "question": e["question"], "error": f"{ex.__class__.__name__}: {ex}"[:300],
                       "correct": False}
            rows.append(row)
            if i % 25 == 0:
                log(f"  {system}: {i}/{len(chosen)}")
        if monitor:
            monitor.mark(system, "end", len(chosen))
    return rows


# ------------------------------------------------------------------------------ out-of-catalogue (Part O)
OOC_SYSTEMS = {"mas", "mas-t2s_template", "mas-t2s_legacy", "single_agent", "llm_only"}
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _is_id(v: str) -> bool:
    return bool(re.match(r"^(https?://|urn:|_:)", v)) or bool(re.match(r"^[A-Za-z][\w-]*:[A-Za-z_][\w-]*$", v))


def gold_values(rows: list[dict] | None) -> list[str]:
    """The values a correct answer has to state: non-empty, non-identifier cells (distinct, at most 30)."""
    out = []
    for r in rows or []:
        for k, v in r.items():
            v = str(v).strip()
            if v and not str(k).startswith("_n_") and not _is_id(v):
                out.append(v)
    return list(dict.fromkeys(out))[:30]


_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:[T ][\d:.+Z-]*)?", re.I)
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")


def value_recall(gold: list[str], answer: str) -> float | None:
    """Share of the gold values the answer states, no LLM. Numbers within 1 % (also written as words: "one
    hazard" states 1); dates by their day (2012-09-01T00:00:00 = 2012-09-01); text case-insensitive. Digits
    inside dates and clock times of the answer ("detected 2026-10-23 04:21") are not counted as numbers."""
    if not gold:
        return None
    a = (answer or "").lower()
    days = set(_DATE.findall(a))
    plain = _TIME.sub(" ", _DATE.sub(" ", a))
    nums = [float(x) for x in _NUM.findall(plain.replace(",", ""))]
    nums += [float(_WORDS[w]) for w in re.findall(r"[a-z]+", plain) if w in _WORDS]
    words = " " + re.sub(r"[^a-z0-9]+", " ", a) + " "
    hit = 0
    for g in gold:
        d = _DATE.fullmatch(g.strip().lower())
        if d:
            hit += d.group(1) in days
            continue
        try:
            x = float(g)
            hit += any(abs(n - x) <= max(0.01 * abs(x), 0.05) for n in nums)
        except ValueError:
            hit += (" " + re.sub(r"[^a-z0-9]+", " ", g.lower()).strip() + " ") in words
    return hit / len(gold)


def ooc_reference(gold_rows: list[dict] | None) -> str:
    from ..agents.workers import rows_text

    if not gold_values(gold_rows):
        return "Nothing: the knowledge graph has no data that answers this question."
    return "The knowledge graph answer (all of these values):\n" + rows_text(gold_rows, limit=20)


async def run_ooc(settings: Settings, systems: list[str], items: list[dict], llm: LLMClient, use_judge: bool = True,
                  log=print, monitor=None) -> list[dict]:
    """Out-of-catalogue questions through the whole system: what does the NL-to-SPARQL pipeline change for the
    user? Per answer: kg_F1 (the KG agent's evidence rows vs the gold query, result-set F1 as in t2s-ablation),
    value_recall (gold values stated in the answer text, no LLM) and the judge grade against the gold rows."""
    import importlib

    from ..kg.ffonto_bridge import FfontoBridge
    from ..tools.bus import InProcessBus
    from ..tools.toolkit import Toolkit
    from .baselines import llm_only, single_agent
    from .ooc import display_select

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise RuntimeError("Part O needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    M = importlib.import_module("qa.metrics")
    items = [it for it in items if it.get("gold_sparql")]
    if not items:
        raise RuntimeError("no item has a gold_sparql: pass the out-of-catalogue file with --dataset")
    gold = {}
    for it in items:
        res = display_select(br.qa["config"], br.qa.get("kg"), it["gold_sparql"], timeout=30)
        gold[it["id"]] = res["rows"] if res.get("ok") else None
    items = [it for it in items if gold[it["id"]] is not None]
    log(f"Part O: {len(items)} out-of-catalogue questions with a runnable gold query")
    tk = Toolkit(settings, llm=llm)
    rows = []
    for system in systems:
        s_set = settings_for(settings, system)
        if monitor:
            monitor.mark(system, "start")
        for i, it in enumerate(items, 1):
            day, rec = it.get("date"), it.get("record")
            q = it["question"] + (f" (weather record of {day})" if day and not rec else "")
            t0 = time.perf_counter()
            try:
                if system == "single_agent":
                    out = await single_agent(q, InProcessBus(tk), llm, tk.catalog.menu(),
                                             f"selected record {rec}" if rec else "")
                elif system == "llm_only":
                    out = await llm_only(q, llm)
                else:
                    out = await run_mas(s_set, tk, llm, Request(q, record=rec))
                err = None
            except Exception as e:  # noqa: BLE001
                out, err = {"answer": "", "issues": [], "trace": {}}, f"{e.__class__.__name__}: {e}"[:300]
            g = gold[it["id"]]
            ev = out.get("kg_evidence")

            def rows_of(evs):
                return [{k: v for k, v in r.items() if not str(k).startswith("_n_")}
                        for e in evs for r in e.get("rows") or [] if isinstance(r, dict)]

            # kg_P/R/F1: the rows of the step that answers the question (the NL-to-SPARQL output, as in
            # t2s-ablation); kg_F1_all: every KG row in the evidence, context CQs included (diluted by design)
            p_ = r_ = f1 = f1_all = None
            if ev is not None:                                                # MAS systems only
                p_, r_, f1 = M.result_set_prf(rows_of([e for e in ev if e.get("answers")]), g)[:3]
                f1_all = M.result_set_prf(rows_of(ev), g)[2]
            gv = gold_values(g)
            row = {"id": it["id"], "system": system, "family": it.get("family"), "unseen": it.get("unseen"),
                   "question": it["question"], "reference": ooc_reference(g), "error": err,
                   "kg_P": p_, "kg_R": r_, "kg_F1": f1, "kg_exact": (f1 == 1.0) if f1 is not None else None,
                   "kg_F1_all": f1_all,
                   "value_recall": value_recall(gv, out.get("answer", "")), "gold_values": gv[:10],
                   **{k: v for k, v in out.items() if k != "kg_evidence"}}
            row["latency_s"] = row.get("latency_s") or round(time.perf_counter() - t0, 2)
            if use_judge and (out.get("answer") or "").strip():
                try:
                    j = await llm.chat_json("judge", JUDGE_SYSTEM, JUDGE_A_USER.format(
                        q=it["question"], ref=row["reference"], ans=out["answer"]))
                    gr = str(j.get("grade", "")).lower()
                    row["judge_grade"], row["judge_why"] = (gr if gr in GRADE else "error"), str(j.get("why", ""))[:200]
                except Exception as e:  # noqa: BLE001
                    row["judge_grade"], row["judge_why"] = "error", e.__class__.__name__
            elif use_judge:
                row["judge_grade"], row["judge_why"] = "no_answer", "empty answer"
            row["judge_score"] = GRADE.get(row.get("judge_grade")) if use_judge else None
            row["correct"] = (row.get("judge_grade") == "correct") if use_judge else \
                ((row["value_recall"] or 0) >= 0.5)
            rows.append(row)
            if i % 10 == 0:
                log(f"  {system}: {i}/{len(items)}")
        if monitor:
            monitor.mark(system, "end", len(items))
    return rows


# ------------------------------------------------------------------------------ summary
def _ci(vals) -> str:
    v = [float(x) for x in vals if x is not None]
    if not v:
        return "-"
    m, lo, hi = bootstrap_ci(v)
    return f"{m:.3f} [{lo:.3f}-{hi:.3f}]"


def summarize(rows: list[dict], systems: list[str], part: str, use_judge: bool) -> tuple[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["system"]].append(r)
    metrics = (["correct", "rule_check", "hazard_recall", "cited_hazard_recall", "grounded_rate", "intent_correct"]
               if part == "B" else ["correct", "judge_score", "kg_P", "kg_R", "kg_F1", "kg_exact", "kg_F1_all", "value_recall"]
               if part == "O" else ["correct", "judge_score", "result_P", "result_R", "result_F1", "token_F1", "yes_no",
                                    "route_ok", "cq_ok"])
    lines = [f"# End-to-end evaluation, Part {part}", "",
             f"{len({r['id'] for r in rows})} questions × {len(systems)} systems · "
             f"'correct' = {'LLM judge grade correct' if use_judge else ('gold values stated >= 0.5' if part == 'O' else 'rule check passed')}", "",
             "| system | " + " | ".join(metrics) + " | p50 s | tool calls | LLM calls | tokens | errors |",
             "|" + "---|" * (len(metrics) + 6)]
    summary: dict = {"systems": {}}
    for s in systems:
        rs = by[s]
        lat = [r.get("latency_s", r.get("seconds")) for r in rs if r.get("latency_s", r.get("seconds")) is not None]
        cells = [_ci([r.get(m) for r in rs]) for m in metrics]
        p50 = statistics.median(lat) if lat else None
        tc = statistics.mean([r.get("tool_calls") or 0 for r in rs]) if rs else 0
        lc = statistics.mean([r.get("llm_calls") or 0 for r in rs]) if rs else 0
        errs = sum(1 for r in rs if r.get("error"))
        tok = [r.get("tokens") for r in rs if r.get("tokens")]
        tk_ = f"{statistics.mean(tok):.0f}" if tok else "-"
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {p50 if p50 is None else round(p50, 2)} | {tc:.1f} | {lc:.1f} | "
                     f"{tk_} | {errs} |")
        summary["systems"][s] = {m: [r.get(m) for r in rs].count(None) for m in metrics}
    base = systems[0]
    ref = {r["id"]: bool(r.get("correct")) for r in by[base]}
    if len(systems) > 1:
        lines += ["", f"McNemar (exact) on 'correct' vs {base}:", ""]
        for s in systems[1:]:
            other = {r["id"]: bool(r.get("correct")) for r in by[s]}
            keys = sorted(set(ref) & set(other))
            t = mcnemar([ref[k] for k in keys], [other[k] for k in keys])
            lines.append(f"- {s}: {base}-only correct {t['b']}, {s}-only correct {t['c']}, p = {t['p']:.4f}")
    if part == "B":
        qtypes = sorted({r["qtype"] for r in rows}, key=lambda x: int(x[1:]))
        lines += ["", "## Correct by question type", "", "| qtype | n | " + " | ".join(systems) + " |",
                  "|" + "---|" * (len(systems) + 2)]
        for q in qtypes:
            n = len([r for r in by[base] if r["qtype"] == q])
            cells = []
            for s in systems:
                v = [float(bool(r.get("correct"))) for r in by[s] if r["qtype"] == q]
                cells.append(f"{sum(v) / len(v):.2f}" if v else "-")
            lines.append(f"| {q} | {n} | " + " | ".join(cells) + " |")
        att = {s: Counter(r.get("attribution") for r in by[s] if r.get("attribution")) for s in systems if s.startswith("mas")}
        if any(att.values()):
            lines += ["", "## Error attribution (first agent that went wrong, wrong answers only)", ""]
            for s, c in att.items():
                if c:
                    lines.append(f"- {s}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    if part == "A":
        lines += ["", "## KG result vs the gold CQ's rows for the same record (what the NL-to-SPARQL step returned)",
                  "", "The judge compares the answer with the dataset's written reference, which often states facts "
                  "seen in the image that the knowledge graph does not hold; result_F1 compares the KG rows with "
                  "the gold CQ's rows (as in t2s-ablation, an empty gold = 'nothing' is right when nothing is "
                  "returned).", "",
                  "| system | gold has rows: n | result_F1 | gold empty: n | correct 'nothing' |", "|---|---|---|---|---|"]
        for s in systems:
            ans = [r for r in by[s] if (r.get("gold_n_rows") or 0) > 0]
            emp = [r for r in by[s] if r.get("gold_n_rows") == 0]
            f = [r.get("result_F1") or 0.0 for r in ans]
            e_ = [1.0 if not (r.get("n_rows") or 0) else 0.0 for r in emp]
            lines.append(f"| {s} | {len(ans)} | {sum(f) / len(f):.3f} | {len(emp)} | "
                         f"{(sum(e_) / len(e_)) if e_ else 0:.1%} |" if ans else f"| {s} | 0 | - | {len(emp)} | - |")
    if part == "O":
        lines += ["", "## Design vs unseen question families ('correct' and KG evidence F1)", "",
                  "| system | design: correct | design: kg_F1 | unseen: correct | unseen: kg_F1 |", "|---|---|---|---|---|"]
        for s in systems:
            cells = []
            for flag in (False, True):
                sub = [r for r in by[s] if bool(r.get("unseen")) == flag]
                c = [float(bool(r.get("correct"))) for r in sub]
                f = [r["kg_F1"] for r in sub if r.get("kg_F1") is not None]
                cells += [f"{sum(c) / len(c):.2f} (n={len(c)})" if c else "-",
                          f"{sum(f) / len(f):.2f}" if f else "-"]
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
    if part in ("A", "O"):
        lines += ["", "## Intent the planner chose (a KG question routed to the live pipeline gets no CQ choice)", "",
                  "| system | intent | questions | correct |", "|---|---|---|---|"]
        for s in systems:
            c = defaultdict(list)
            for r in by[s]:
                c[r.get("intent") or "?"].append(bool(r.get("correct")))
            for k, v in sorted(c.items(), key=lambda x: -len(x[1])):
                lines.append(f"| {s} | {k} | {len(v)} | {sum(v) / len(v):.2f} |")
    routed = [r for r in rows if r.get("t2s_routes")]
    if routed:
        lines += ["", "## NL-to-SPARQL route inside the system (KG steps; a question can have several)", "",
                  "| system | route | questions | correct |", "|---|---|---|---|"]
        for s in systems:
            c = defaultdict(list)
            for r in by[s]:
                for rt in dict.fromkeys(r.get("t2s_routes") or []):
                    c[rt].append(bool(r.get("correct")))
            for rt, v in sorted(c.items(), key=lambda x: -len(x[1])):
                lines.append(f"| {s} | {rt} | {len(v)} | {sum(v) / len(v):.2f} |")
    errs = Counter()
    for r in rows:
        for st in (r.get("trace") or {}).get("steps", []):
            if not st.get("ok") and not str(st.get("error") or "").startswith("skipped"):
                errs[(r["system"], st.get("agent"), str(st.get("error"))[:140])] += 1
        for c in (r.get("trace") or {}).get("calls", []):
            if not c.get("ok"):
                errs[(r["system"], c.get("tool"), str(c.get("error"))[:140])] += 1
    if errs:
        lines += ["", "## Most frequent step / tool errors (check these first: they are setup problems, not answers)", ""]
        lines += [f"- {n} × {s} · {a}: {e}" for (s, a, e), n in errs.most_common(8)]
    if use_judge:
        grades = {s: Counter(r.get("judge_grade") for r in by[s]) for s in systems}
        lines += ["", "Judge grades: " + "; ".join(f"{s}: " + ", ".join(f"{k} {v}" for k, v in g.most_common())
                                                   for s, g in grades.items())]
    return "\n".join(lines) + "\n", summary


def write_outputs(out_dir: Path, rows: list[dict], md: str, use_judge: bool, part: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str, ensure_ascii=False) + "\n")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    if use_judge:
        judged = [r for r in rows if r.get("judge_grade") in GRADE]
        sample = random.Random(1).sample(judged, min(100, len(judged)))
        with (out_dir / "human_check.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "system", "question", "reference", "answer", "judge_grade", "human_grade"])
            w.writeheader()
            for r in sample:
                w.writerow({"id": r["id"], "system": r["system"], "question": r.get("question"),
                            "reference": r.get("reference") or r.get("reference", ""), "answer": r.get("answer"),
                            "judge_grade": r["judge_grade"], "human_grade": ""})


def judge_agreement(path: Path) -> dict:
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r.get("human_grade", "").strip()]
    if not rows:
        raise ValueError("fill the human_grade column (correct / partial / wrong / no_answer) first")
    j = [r["judge_grade"].strip().lower() for r in rows]
    h = [r["human_grade"].strip().lower() for r in rows]
    jb = [x == "correct" for x in j]
    hb = [x == "correct" for x in h]
    return {"n": len(rows), "agreement": sum(a == b for a, b in zip(j, h)) / len(rows),
            "kappa_4_grades": cohen_kappa(j, h), "kappa_correct_vs_not": cohen_kappa([str(x) for x in jb], [str(x) for x in hb]),
            "judge_correct_rate": sum(jb) / len(jb), "human_correct_rate": sum(hb) / len(hb)}


def load_items(path: Path, split: str, limit: int | None, seed: int = 3, qtypes: list[str] | None = None) -> list[dict]:
    items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if split != "all":
        items = [i for i in items if i.get("split", split) == split]
    if qtypes:
        items = [i for i in items if i.get("qtype") in qtypes]
    if limit and len(items) > limit:                # stratified by question type, reproducible
        by = defaultdict(list)
        for i in items:
            by[i.get("qtype", "")].append(i)
        rnd = random.Random(seed)
        for v in by.values():
            rnd.shuffle(v)
        out, k = [], 0
        while len(out) < limit:
            for v in by.values():
                if k < len(v) and len(out) < limit:
                    out.append(v[k])
            k += 1
        items = out
    return items


ANSWER_SLOTS = ("planner", "sparql", "synthesizer", "verifier", "rag_grader")   # every text role


def _slot_model(llm: LLMClient, slot: str) -> str | None:
    try:
        return llm.spec(slot).get("model")
    except Exception:  # noqa: BLE001
        spec = dict((llm.settings.models.get("slots") or {}).get(slot) or {})
        spec.update(llm.slot_overrides.get(slot, {}))
        return spec.get("model")


def compare_runs(dirs: list[Path], system: str = "mas") -> str:
    """Model comparison across e2e runs (one run per --model). Only questions answered in every run are scored,
    so each model is judged on exactly the same items."""
    runs = {}
    for d in dirs:
        rows = [json.loads(l) for l in (d / "items.jsonl").open(encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["system"] == system]
        if not rows:
            continue
        name = rows[0].get("answer_model") or d.name
        runs[name] = {r["id"]: r for r in rows}
    if len(runs) < 2:
        raise SystemExit(f"need at least two runs that contain system '{system}'")
    common = sorted(set.intersection(*(set(v) for v in runs.values())))
    judges = {r.get("judge_model") for v in runs.values() for r in v.values()}
    metrics = ["correct", "rule_check", "hazard_recall", "cited_hazard_recall", "grounded_rate", "intent_correct"]
    lines = [f"# Model comparison · system '{system}'", "",
             f"{len(common)} questions answered in all {len(runs)} runs · judge: {', '.join(sorted(map(str, judges)))}"
             + ("  (WARNING: different judges, scores not comparable)" if len(judges) > 1 else ""), "",
             "| model | " + " | ".join(metrics) + " | p50 s | errors |", "|" + "---|" * (len(metrics) + 3)]
    order = sorted(runs, key=lambda m: -statistics.mean([float(bool(runs[m][k].get("correct"))) for k in common]))
    for m in order:
        rs = [runs[m][k] for k in common]
        lat = [r.get("latency_s") for r in rs if r.get("latency_s") is not None]
        lines.append(f"| {m} | " + " | ".join(_ci([r.get(x) for r in rs]) for x in metrics)
                     + f" | {round(statistics.median(lat), 1) if lat else '-'} | {sum(1 for r in rs if r.get('error'))} |")
    best = order[0]
    lines += ["", f"McNemar (exact) on 'correct' vs best ({best}), Holm-corrected:", ""]
    tests = []
    for m in order[1:]:
        t = mcnemar([bool(runs[best][k].get("correct")) for k in common], [bool(runs[m][k].get("correct")) for k in common])
        tests.append((m, t))
    k = len(tests)
    ranked = sorted(tests, key=lambda x: x[1]["p"])
    prev = 0.0
    for i, (m, t) in enumerate(ranked):
        adj = max(prev, min(1.0, t["p"] * (k - i)))
        prev = adj
        lines.append(f"- {m}: {best}-only correct {t['b']}, {m}-only correct {t['c']}, p = {t['p']:.4f}, "
                     f"Holm p = {adj:.4f}{' (significant)' if adj < 0.05 else ''}")
    return "\n".join(lines)


def main_e2e(settings: Settings, part: str, systems: list[str], dataset: str | None, split: str, limit: int | None,
             use_judge: bool, include_rag: bool = False, qtypes: list[str] | None = None,
             judge_model: str | None = None, store_kind: str = "graphdb", repository: str = "ffonto-eval",
             model: str | None = None, example_pool: str = "all", k: int | None = None,
             monitor: bool = True, tag: str | None = None) -> Path:
    overrides = {"judge": {"provider": "ollama", "model": judge_model, "json": True}} if judge_model else {}
    if "judge" not in (settings.models.get("slots") or {}) and not judge_model:
        overrides = {"judge": {"provider": "ollama", "model": "gemma4:12b", "json": True}}
    if model:  # one model for every answering slot: MAS and baselines all use it -> balanced comparison
        overrides.update({sl: {"provider": "ollama", "model": model, **({} if sl == "sparql" else {"json": True})}
                          for sl in ANSWER_SLOTS})
    llm = LLMClient(settings, overrides)
    answer_model = _slot_model(llm, "synthesizer")
    judge_name = _slot_model(llm, "judge") if use_judge else None
    from .harness import preflight
    for sl in ("synthesizer",) + (("judge",) if use_judge else ()):
        why = preflight(llm, sl)
        if why:
            raise SystemExit(f"{sl} model {_slot_model(llm, sl)} not usable: {why}")
    from ..kg.t2s_router import pipeline as t2s_pipeline

    if any(t2s_pipeline(settings_for(settings, s)) == "hybrid2-trust" for s in systems if s.startswith("mas")):
        why = embed_preflight(settings)                  # PtC linking v2 needs the embedding model
        if why:
            raise SystemExit(why)
    if use_judge and judge_name == answer_model:
        print(f"WARNING: the judge ({judge_name}) is the model under test; it may favour its own answers. "
              f"Use --judge-model with a different model family.")
    known = {"mas", "single_agent", "llm_only", "plain_rag", "ffonto"}
    if part == "O" and set(systems) - OOC_SYSTEMS:
        raise SystemExit(f"Part O systems: {', '.join(sorted(OOC_SYSTEMS))}")
    for s in systems:
        if s.startswith("mas-") and s.split("-", 1)[1] not in {**ABLATIONS, **T2S_SYSTEMS}:
            raise SystemExit(f"unknown system {s}; variants: "
                             f"{', '.join('mas-' + a for a in [*ABLATIONS, *T2S_SYSTEMS])}")
        if not s.startswith("mas-") and s not in known:
            raise SystemExit(f"unknown system {s}; choose from {', '.join(sorted(known))} or mas-<ablation>")
    from .harness import apply_planner_options

    pool_file = (Path(dataset) if (dataset and part == "A") else settings.root / "eval" / "datasets" / "golden_partA.jsonl")
    if example_pool == "dev" and not pool_file.exists():
        raise SystemExit(f"--example-pool dev needs {pool_file} (run wfmas golden-import first)")
    apply_planner_options(settings, str(pool_file), example_pool, k)
    from .resources import ResourceMonitor

    base = ((settings.models.get("providers") or {}).get("ollama") or {}).get("base_url")
    mon = ResourceMonitor(base, enabled=monitor).start()
    started = datetime.now()
    try:
        if part == "B":
            ds = Path(dataset) if dataset else settings.root / "eval" / "datasets" / "golden_partB.jsonl"
            scs = {s.id: s for s in load_scenarios(ds.with_name("golden_partB_scenarios.jsonl"))}
            items = load_items(ds, split, limit, qtypes=qtypes)
            rows = asyncio.run(run_partb(settings, systems, items, scs, llm, use_judge, store_kind=store_kind,
                                         repository=repository, monitor=mon))
        elif part == "O":
            if not dataset:
                raise SystemExit("Part O needs --dataset <out-of-catalogue file> (from wfmas ooc-import)")
            ds = Path(dataset)
            if ds.suffix.lower() == ".csv":
                raise SystemExit(f"{ds} is the review sheet. Part O needs the .jsonl that `wfmas ooc-import` wrote "
                                 f"from it (the same file the final t2s-ablation run used).")
            items = load_items(ds, "all", None)
            if limit:
                random.Random(3).shuffle(items)
                items = items[:limit]
            rows = asyncio.run(run_ooc(settings, systems, items, llm, use_judge, monitor=mon))
        else:
            ds = Path(dataset) if dataset else settings.root / "eval" / "datasets" / "golden_partA.jsonl"
            items = load_items(ds, split, None)
            rows = asyncio.run(run_parta(settings, systems, items, llm, use_judge, include_rag, limit, monitor=mon))
    finally:
        mon.stop()
    for r in rows:
        r["answer_model"] = answer_model
        r["judge_model"] = judge_name
    md, _ = summarize(rows, systems, part, use_judge)
    md = md.replace("\n", f"\n\nAnswer model (all systems): {answer_model} · judge: {judge_name or 'none'}\n", 1)
    name = re.sub(r"[^A-Za-z0-9.]+", "-", answer_model or "default") + (f"_{tag}" if tag else "")
    out = settings.root / settings.get("paths.runs_dir", "runs") / f"{datetime.now():%Y%m%d_%H%M%S}_e2e_{part}_{name}"
    write_outputs(out, rows, md, use_judge, part)
    res = mon.write(out, sorted({m for m in (answer_model, judge_name) if m}))
    (out / "run.json").write_text(json.dumps({
        "part": part, "systems": systems, "dataset": str(ds), "split": split, "limit": limit,
        "qtypes": qtypes, "answer_model": answer_model, "judge_model": judge_name, "example_pool": example_pool,
        "k": settings.get("ffonto_v2.n_examples", 8), "context_window": settings.get("llm.context_window", 8192),
        "t2s_engine": settings.get("t2s.engine", "compact"),
        "t2s_pipeline": {s: _pipeline_name(settings, s) for s in systems if s.startswith("mas")}, "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "throughput": {s: v.get("questions_per_hour") for s, v in res["per_system"].items()}}, indent=2),
        encoding="utf-8")
    return out


def _pipeline_name(settings: Settings, system: str) -> str:
    from ..kg.t2s_router import pipeline as t2s_pipeline

    p = t2s_pipeline(settings_for(settings, system))
    return f"legacy ({settings.get('t2s.engine', 'compact')})" if p == "legacy" else p


def embed_preflight(settings: Settings) -> str | None:
    """None if the embedding model for PtC concept linking answers; else what to do."""
    import requests

    base = ((settings.models.get("providers") or {}).get("ollama") or {}).get("base_url") or "http://localhost:11434"
    base = base.rstrip("/").removesuffix("/v1")          # models.yaml gives the OpenAI-style .../v1 URL
    model = str(settings.get("ptc.embed_model", "bge-m3"))
    try:
        r = requests.post(f"{base}/api/embed", json={"model": model, "input": ["fire"]}, timeout=120)
        r.raise_for_status()
        if r.json().get("embeddings"):
            return None
        why = "no embeddings returned"
    except Exception as e:  # noqa: BLE001
        why = f"{e.__class__.__name__}: {str(e)[:150]}"
    return (f"PtC concept linking needs the embedding model {model} at {base} ({why}).\n"
            f"Run `ollama pull {model}`, or set ptc.embed_model in config/settings.yaml.")


# ------------------------------------------------------------------------------ grading afterwards
JUDGE_A_USER = "Question: {q}\nReference answer: {ref}\nSystem answer: {ans}"


def grade_run(settings: Settings, run: Path, judge_model: str, dataset: Path | None = None, log=print) -> Path:
    """Grade a run made with --no-judge, in one pass with one judge model (`wfmas grade`).

    Two-pass evaluation for GPUs that cannot hold the answer model and the judge at once: the answers are
    produced with only the answer model loaded, then the judge is loaded once for all of them. The result is
    the same run as if the judge had been on: judge_grade, correct, error attribution, summary.md and
    human_check.csv. The ungraded rows are kept in items_nojudge.jsonl."""
    import shutil

    from .harness import preflight

    rows = [json.loads(x) for x in (run / "items.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    meta_f = run / "run.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    part = meta.get("part") or ("B" if any(r.get("qtype") for r in rows) else "A")
    systems = meta.get("systems") or list(dict.fromkeys(r["system"] for r in rows))
    ds = dataset or (Path(meta["dataset"]) if meta.get("dataset") else None)
    gold = {}
    if ds and ds.exists():
        gold = {it["id"]: it for it in (json.loads(x) for x in ds.read_text(encoding="utf-8").splitlines() if x.strip())}
    if judge_model in {r.get("answer_model") for r in rows}:
        log(f"WARNING: {judge_model} also wrote these answers; it may favour them. Use a different model family.")
    llm = LLMClient(settings, {"judge": {"provider": "ollama", "model": judge_model, "json": True}})
    why = preflight(llm, "judge")
    if why:
        raise SystemExit(f"judge model {judge_model} not usable: {why}")
    if not (run / "items_nojudge.jsonl").exists():
        shutil.copy(run / "items.jsonl", run / "items_nojudge.jsonl")

    async def go():
        for i, r in enumerate(rows, 1):
            ans = r.get("answer") or ""
            if not ans.strip():
                g, w = "no_answer", "empty answer"
            elif part == "B":
                it = gold.get(r["id"]) or r
                g, w = await judge(llm, {**it, "question": it.get("question") or r.get("question")}, ans)
            else:
                try:
                    out = await llm.chat_json("judge", JUDGE_SYSTEM, JUDGE_A_USER.format(
                        q=r.get("question"), ref=r.get("reference") or "", ans=ans))
                    g = str(out.get("grade", "")).lower()
                    g, w = (g if g in GRADE else "error"), str(out.get("why", ""))[:200]
                except Exception as e:  # noqa: BLE001
                    g, w = "error", e.__class__.__name__
            r["judge_grade"], r["judge_why"], r["judge_model"] = g, w, judge_model
            r["correct"] = g == "correct"
            if part in ("A", "O"):
                r["judge_score"] = GRADE.get(g)
            elif r["system"].startswith("mas"):
                r.pop("attribution", None)
                if not r["correct"] and r.get("trace"):
                    r["attribution"] = attribute(gold.get(r["id"]) or r, r)
            if i % 50 == 0:
                log(f"  graded {i}/{len(rows)}")

    asyncio.run(go())
    md, _ = summarize(rows, systems, part, True)
    md = md.replace("\n", f"\n\nAnswer model (all systems): {rows[0].get('answer_model') if rows else '-'} · "
                          f"judge: {judge_model} (graded after the run)\n", 1)
    write_outputs(run, rows, md, True, part)
    meta.update(judge_model=judge_model, graded_at=datetime.now().isoformat(timespec="seconds"))
    meta_f.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if (run / "items_rescored.jsonl").exists():
        log("NOTE: items_rescored.jsonl was made before grading; run `wfmas rescore` again to refresh it.")
    return run
