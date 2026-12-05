"""Worker agents. Each one runs a plan step, calls tools only through the bus, and returns
evidence items with citation IDs. Iterative Optimization of Retrieval (IORS) lives here:
each agent widens its search along a configured ladder and stops as soon as the evidence
is sufficient."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..kg.cq import CQCatalog
from ..live.geo import haversine_km, parse_wkt_point
from ..llm import LLMClient
from ..tools.bus import BaseBus, ToolError
from .prompts import RAG_GRADER_SYSTEM, SPARQL_SYSTEM
from .state import Evidence, EvidenceLedger, PlanStep, Request, StepResult


@dataclass
class Deps:
    bus: BaseBus
    llm: LLMClient
    settings: Any
    catalog: CQCatalog
    core_cqs: dict = field(default_factory=dict)    # FFOnto CQ01-CQ26 (ffonto-v2), id -> {title, focus, ...}
    t2s_catalog: Any = None                          # compact text-to-SPARQL cards (loaded on first use)
    schema_graph: Any = None                         # Plan-then-Compile schema graph (loaded on first use)
    value_index: Any = None                          # PtC linking v2: stored names (loaded on first use)


def short(v: Any) -> str:
    s = str(v)
    if s.startswith("http"):
        return re.split(r"[#/]", s.rstrip("/"))[-1]
    return s


def rows_text(rows: list[dict], limit: int = 15) -> str:
    if not rows:
        return "(no rows)"
    cols = list(dict.fromkeys(k for r in rows for k in r))
    lines = [" | ".join(cols)]
    for r in rows[:limit]:
        lines.append(" | ".join(_cell(r.get(c)) for c in cols))
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more rows")
    return "\n".join(lines)


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
    s = " ".join(short(x) for x in str(v).split(" ")) if str(v).startswith("http") else str(v)
    return s[:120]


# ============================================================================ resolve
async def resolve_agent(step: PlanStep, req: Request, ctx: dict, led: EvidenceLedger, d: Deps) -> StepResult:
    r = StepResult(step.id, "resolve", True)
    p = step.params
    lat = req.lat if req.lat is not None else p.get("lat")
    lon = req.lon if req.lon is not None else p.get("lon")
    place = req.place or p.get("place")
    if req.record:
        out = await d.bus.call("kg.run_cq", {"cq_id": "CQL05", "params": {"record": req.record}})
        row = (out.get("rows") or [{}])[0]
        ctx.update(event=row.get("event"), eventCode=row.get("eventCode"),
                   label=f"record {short(req.record)}", record_site=row.get("site"))
        if row.get("wkt"):
            try:
                lat, lon = parse_wkt_point(row["wkt"])
            except (ValueError, IndexError):
                r.notes.append(f"record centerWKT not readable: {row['wkt']}")
        parts = [f"Selected record {short(req.record)}"]
        if lat is not None:
            parts.append(f"was captured at {lat:.4f}, {lon:.4f}")
        if row.get("captureTime"):
            parts.append(f"on {str(row['captureTime'])[:16].replace('T', ' ')} UTC")
        if row.get("eventCode"):
            parts.append(f"(fire event {row['eventCode']})")
        if lat is None:
            parts.append("has no location (no ffonto:centerWKT), so live satellite and weather data cannot be matched to it")
            ctx["no_location"] = True
        r.evidence.append(led.add(Evidence(led.new_id("kg"), "kg", " ".join(parts) + ".", "CQL05", step.id,
                                           out.get("rows"), out.get("sparql"))))
    if lat is None and place and not req.area:
        from ..live.countries import country_code

        code = country_code(place)
        if code:                       # a whole country: FIRMS by country code, not one geocoded point
            ctx.update(area=code, label=f"{place.strip()} (whole country)")
            r.evidence.append(led.add(Evidence(
                led.new_id("live"), "live", f"'{place}' is a country: live satellite data are searched for the whole "
                f"country ({code}); fire weather needs a town or coordinates", "country code", step.id, [])))
            r.notes.append(f"place '{place}' is a country: area {code}")
            r.context_updates = dict(ctx)
            return r
    if lat is None and place:
        g = await d.bus.call("weather.geocode", {"name": place})
        if g["results"]:
            top = g["results"][0]
            lat, lon = float(top["lat"]), float(top["lon"])
            label = ", ".join(x for x in (top["name"], top.get("admin1"), top.get("country")) if x)
            ctx["label"] = label
            r.evidence.append(led.add(Evidence(
                led.new_id("live"), "live", f"'{place}' resolved to {label} at {lat:.4f}, {lon:.4f}",
                "Open-Meteo geocoding", step.id, g["results"][:3])))
        else:                          # never answer for the default region when the user named another place
            r.notes.append(f"place '{place}' not found by geocoder")
            ctx.update(area="unresolved", label=f"'{place}' (not found)", unresolved_place=place)
            r.evidence.append(led.add(Evidence(
                led.new_id("live"), "live", f"The place '{place}' could not be located, so no live data were fetched "
                f"for it (the default region {d.settings.get('region.default_name')} was not used instead). Name a "
                f"town or city, or give coordinates.", "geocoding", step.id, [])))
            r.context_updates = dict(ctx)
            return r
    if lat is None:
        area = req.area or "default"
        default_label = f"{d.settings.get('region.default_name')} (default region)"
        ctx["area"] = area
        ctx["label"] = ctx.get("label") or (default_label if area == "default" else area)
        r.notes.append(f"no point location; using area {area}")
        r.context_updates = dict(ctx)
        return r
    ctx.update(lat=float(lat), lon=float(lon))
    ctx.setdefault("label", f"{float(lat):.4f}, {float(lon):.4f}")
    if not ctx.get("site"):
        sites = (await d.bus.call("kg.run_cq", {"cq_id": "CQL09", "params": {}})).get("rows", [])
        best = None
        for s in sites:
            try:
                slat, slon = (float(s["lat"]), float(s["lon"])) if s.get("lat") is not None else parse_wkt_point(s["wkt"])
            except (KeyError, ValueError, TypeError):
                continue
            km = haversine_km(lat, lon, slat, slon)
            if km <= 5 and (best is None or km < best[1]):
                best = (s, km)
        if best:
            ctx.update(site=best[0]["site"], label=best[0].get("label") or short(best[0]["site"]))
            r.notes.append(f"matched known site {ctx['label']} ({best[1]:.1f} km)")
        else:
            reg = await d.bus.call("kg.register_site", {"label": ctx["label"], "lat": lat, "lon": lon})
            ctx.update(site=reg["site"])
            r.notes.append("registered query location as a site in the live graph")
    r.context_updates = dict(ctx)
    return r


# ============================================================================ live data
async def live_data_agent(step: PlanStep, req: Request, ctx: dict, led: EvidenceLedger, d: Deps) -> StepResult:
    kind = step.params.get("kind", "hotspots")
    r = StepResult(step.id, "live_data", True)
    if ctx.get("no_location"):
        r.ok, r.error = False, "the selected record has no location, so live data cannot be matched to it"
        return r
    if kind == "fwi":
        if ctx.get("lat") is None:
            r.ok, r.error = False, ("FWI needs a point location" if not ctx.get("area") or ctx["area"] == "default"
                                    else f"fire weather needs a town or coordinates, not {ctx.get('label')}")
            return r
        f = await d.bus.call("weather.fwi", {"lat": ctx["lat"], "lon": ctx["lon"], "site": ctx.get("site")})
        t = f["today"]
        from ..live.trend import sentence as trend_sentence

        trend = ", ".join(f"{x['date'][5:]}: {x['fwi']:.1f}" for x in f["trend"])
        ctx["danger"] = f["danger"]
        # the trend direction is decided by code (least squares, 10 % dead band), not left to the writer
        direction = trend_sentence([x["fwi"] for x in f["trend"]], [x["date"][5:] for x in f["trend"]]) \
            if len(f["trend"]) >= 3 else ""
        r.evidence.append(led.add(Evidence(
            led.new_id("live"), "live",
            f"Fire Weather Index at {ctx.get('label')} on {t['date']}: FWI {t['fwi']:.1f}; today's fire danger "
            f"class (from the FWI) is {f['danger']}. FFMC {t['ffmc']:.1f}, DMC {t['dmc']:.1f}, DC {t['dc']:.1f}, "
            f"ISI {t['isi']:.1f}, BUI {t['bui']:.1f}; noon weather {t['temp']:.1f} C, RH {t['rh']:.0f}%, wind "
            f"{t['wind']:.0f} km/h, 24 h rain {t['rain']:.1f} mm. FWI last days: {trend}. {direction}".strip(),
            f"{f['source']}", step.id, f)))
        return r

    days = int(step.params.get("days", 2))
    if ctx.get("area") == "unresolved":
        r.ok, r.error = False, f"the place '{ctx.get('unresolved_place')}' could not be located"
        return r
    if ctx.get("lat") is None:
        out = await d.bus.call("firms.get_hotspots", {"area": ctx.get("area"), "days": days})
        r.evidence.append(led.add(_hotspot_evidence(led, out, step.id, ctx, None)))
        return r
    # IORS ladder: widen radius, then days, until at least one likely wildfire (or ladder ends)
    radii = [float(x) for x in d.settings.get("iors.radius_ladder_km", [10, 25, 50])]
    day_ladder = sorted({days, *[int(x) for x in d.settings.get("iors.day_ladder", [1, 2, 5]) if int(x) >= days]})
    max_rounds = int(d.settings.get("iors.max_rounds", 3))
    attempts = [(rad, days) for rad in radii] + [(radii[-1], dd) for dd in day_ladder if dd > days]
    if not d.settings.get("ablation.iors", True):
        attempts = [(radii[0], days)]          # ablation: a single fixed search
    out = None
    tried = []
    for rad, dd in attempts[: max(max_rounds, 1) + 1]:
        out = await d.bus.call("firms.get_hotspots", {"lat": ctx["lat"], "lon": ctx["lon"], "radius_km": rad, "days": dd})
        tried.append(f"{rad:g} km/{dd} d: {out['likely_wildfire']} likely wildfire(s) of {out['total']}")
        out["_radius_km"], out["_days"] = rad, dd
        if out["likely_wildfire"] > 0:
            break
    r.notes.append("IORS rounds: " + "; ".join(tried))
    ctx["hotspot_radius_km"] = out["_radius_km"]
    r.evidence.append(led.add(_hotspot_evidence(led, out, step.id, ctx, tried)))
    return r


def _hotspot_evidence(led: EvidenceLedger, out: dict, step_id: str, ctx: dict, tried: list[str] | None) -> Evidence:
    lat, lon = ctx.get("lat"), ctx.get("lon")
    where = (f"within {out['_radius_km']:g} km of {ctx.get('label')}" if lat is not None
             else f"in {ctx.get('label') or out['area']}")
    cats = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in out["by_category"].items()) or "none"
    lines = [f"NASA FIRMS ({', '.join(out['sources'])}) {where} over the last {out.get('_days', out['days'])} day(s): "
             f"{out['total']} thermal detection(s), {out['likely_wildfire']} classified as likely vegetation fire. "
             f"Categories: {cats}."]
    if out.get("by_context"):
        lines.append("Likely kind of fire (land cover / protected areas): " + ", ".join(
            f"{k.replace('_', ' ')}: {v}" for k, v in out["by_context"].items()) + ".")
    if tried and len(tried) > 1:
        lines.append("Search widened step by step: " + "; ".join(tried) + ".")
    for h in out["hotspots"][:8]:
        dist = f", {haversine_km(lat, lon, h['latitude'], h['longitude']):.1f} km away" if lat is not None else ""
        lines.append(f"- {h['acq_datetime'][:16].replace('T', ' ')} UTC at {h['latitude']:.3f}, {h['longitude']:.3f}"
                     f"{dist}; {h['category'].replace('_', ' ')}; FRP {h['frp'] if h['frp'] is not None else 'n/a'} MW; "
                     f"confidence {h['confidence_raw']} ({h['source']}). Reason: {h['reasons'][0] if h['reasons'] else ''}"
                     + (f". Where: {h['enrichment']['summary']}" if h.get("enrichment") else ""))
    if out.get("truncated"):
        lines.append(f"... {out['truncated']} more detections not listed.")
    return Evidence(led.new_id("live"), "live", "\n".join(lines),
                    f"NASA FIRMS, fetched {out['fetched_at'][:16]}Z", step_id, out)


# ============================================================================ risk
async def risk_agent(step: PlanStep, req: Request, ctx: dict, led: EvidenceLedger, d: Deps) -> StepResult:
    r = StepResult(step.id, "risk", True)
    if ctx.get("no_location"):
        r.ok, r.error = False, "the selected record has no location, so live rules cannot be applied to it"
        return r
    out = await d.bus.call("kg.run_rules", {})
    site = ctx.get("site")
    hazards = [h for h in out["hazards"] if _relevant(h, req, ctx, d)] if site else out["hazards"][:10]
    dropped = [f"{h.get('rule')} {h.get('type')} site={short(h.get('site'))}" for h in out["hazards"] if h not in hazards]
    r.notes.append(f"rules derived {dict(out['derived'])}; {len(hazards)} relevant to this request")
    if dropped:
        r.notes.append("hazards for other sites (not used): " + "; ".join(dropped[:8]))
    r.notes += out.get("warnings", [])
    types = []
    actions = await _actions_for({h["type"] for h in hazards}, d)
    for h in hazards:
        types.append(h["type"])
        act = actions.get(h["type"])
        # the actions travel inside the safety-critical item, so they survive packing and the verifier's append
        r.evidence.append(led.add(Evidence(
            led.new_id("rule", h["rule"]), "rule",
            f"[{h['rule']}] {_words(h['type'])}: {str(h['explanation']).rstrip('. ')}."
            + (f" Recommended actions (FFOnto vocabulary): {'; '.join(act)}." if act else ""),
            f"rule {h['rule']} over the live graph", step.id, {**h, "actions": act or []},
            safety_critical=True, concepts=[h["type"]])))
    # closed-world statement over the rules that ran: a rule that did not fire is an answer ("no"), not a gap
    label = ctx.get("label") or "this area"
    near = d.settings.get("rules.R09_near_km")
    checks = [("R09", "NearbyActiveFire", f"no likely wildfire within {near} km"),
              ("R10", "SpreadingFire", "no evidence that a fire is spreading (no growth in fire radiative power "
                                       "between satellite passes)"),
              ("R11", "ElevatedDangerNearActiveFire", "the fire danger class is not raised by a nearby fire")]
    if req.record:
        checks.append(("R12", "SatelliteSceneConflict", "the satellite data does not contradict the image"))
    fired = set(types)
    warned = {rule for rule, _, _ in checks if any(rule in str(w) for w in out.get("warnings", []))}
    # a rule that could not run (missing inputs: it left a warning) is a data gap, never an "absent" hazard
    negatives = [f"{rule}: {text}" for rule, t, text in checks if t not in fired and rule not in warned]
    if warned - {h["rule"] for h in hazards}:
        r.evidence.append(led.add(Evidence(
            led.new_id("kg"), "kg",
            "No evidence in the knowledge graph for rule(s) " + ", ".join(sorted(warned)) + ": the rule could not be "
            "evaluated (missing input data), so these hazards are unknown.", "rules R09-R12", step.id,
            out.get("warnings"))))
    if negatives:
        r.evidence.append(led.add(Evidence(
            led.new_id("kg"), "kg",
            f"Rule check for {label}: rules R09-R12 were evaluated on the current live data. "
            + ("Rules that fired: " + ", ".join(sorted({h['rule'] for h in hazards})) + ". " if hazards else
               "No rule fired. ")
            + "Rules that did not fire, so these hazards are absent: " + "; ".join(negatives) + ".",
            "rules R09-R12", step.id, {"fired": sorted(fired),
                                       "not_fired": [c[0] for c in checks if c[1] not in fired and c[0] not in warned]})))
    ctx["hazard_types"] = sorted(set(types))
    return r


def _relevant(h: dict, req: Request, ctx: dict, d: Deps) -> bool:
    """Does a derived hazard concern this request? The query site, the selected record's own site, the record
    itself, or (when the hazard carries coordinates) a point within the R09 distance of the query location."""
    sites = {ctx.get("site"), ctx.get("record_site")} - {None}
    if h.get("site") in sites:
        return True
    if req.record and (h.get("record") == req.record or short(req.record) in str(h.get("explanation", ""))):
        return True
    lat, lon = h.get("lat"), h.get("lon")
    if lat is not None and lon is not None and ctx.get("lat") is not None:
        try:
            return haversine_km(float(ctx["lat"]), float(ctx["lon"]), float(lat), float(lon)) \
                <= float(d.settings.get("rules.R09_near_km") or 10)
        except (TypeError, ValueError):
            return False
    return False


def _words(t: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", t).lower()


async def _actions_for(types: set[str], d: Deps) -> dict[str, list[str]]:
    """Mitigating actions per hazard type from the SKOS vocabulary (ffonto:mitigatedBy, CQL06)."""
    base = d.settings.get("ontology.vocab", "http://purl.org/ffonto/vocab#")
    out: dict[str, list[str]] = {}
    for t in sorted(types):
        try:
            res = await d.bus.call("kg.run_cq", {"cq_id": "CQL06", "params": {"hazard": base + t}})
            labels = [str(x.get("actionLabel")) for x in res.get("rows") or [] if x.get("actionLabel")]
            out[t] = list(dict.fromkeys(labels))[:5]
        except Exception:  # noqa: BLE001 - actions are an addition; the hazard itself is still reported
            out[t] = []
    return out


# ============================================================================ KG
def _cq_params(cq, req: Request, ctx: dict, step: PlanStep) -> dict:
    p: dict[str, Any] = {}
    for name in cq.params:
        if name in step.params.get("cq_params", {}):
            p[name] = step.params["cq_params"][name]
        elif name == "record":
            p[name] = req.record
        elif name in ("site", "lat", "lon", "event"):
            p[name] = ctx.get(name)
        elif name == "radius_km" and ctx.get("hotspot_radius_km"):
            p[name] = ctx["hotspot_radius_km"]
    # CQs that take a bounding box (e.g. CQL07): build it around the location, same radius as the hotspot search
    if {"lat_min", "lat_max", "lon_min", "lon_max"} <= set(cq.params) and ctx.get("lat") is not None \
            and "lat_min" not in p:
        from ..live.geo import bbox_around

        w, s, e, n = bbox_around(float(ctx["lat"]), float(ctx["lon"]), float(ctx.get("hotspot_radius_km") or 25))
        p.update(lat_min=s, lat_max=n, lon_min=w, lon_max=e)
    return {k: v for k, v in p.items() if v is not None}


async def kg_agent(step: PlanStep, req: Request, ctx: dict, led: EvidenceLedger, d: Deps) -> StepResult:
    """NL-to-SPARQL. `t2s.pipeline` (kg/t2s_router.py):
      hybrid2-trust (default)  the routing evaluated in t2s-ablation: planner's CQ (empty = trusted "nothing"),
                               PtC with linking v2 when no CQ fits or the CQ listing has the wrong answer shape
      template                 tested CQs only; no CQ fits -> reported as a data gap (comparison system)
      legacy                   the agent before this change (t2s.engine; PtC with exemplars, word-only linking)"""
    from ..kg.t2s_router import pipeline

    r = StepResult(step.id, "kg", True)
    cq_id = step.params.get("cq")
    pl = pipeline(d.settings)
    if cq_id and cq_id not in d.catalog.by_id and cq_id in d.core_cqs:
        if pl == "legacy" or not step.params.get("question"):
            # legacy pipeline, or a context CQ the planner adds next to live data (e.g. the record's CQs in a
            # situational-awareness plan): it does not answer the user's question, so no routing applies
            return await _core_cq(cq_id, step, req, ctx, led, d, r)
        return await _core_cq_routed(cq_id, step, req, ctx, led, d, r, shape=pl == "hybrid2-trust")
    if cq_id:
        cq = d.catalog.get(cq_id)
        params = _cq_params(cq, req, ctx, step)
        missing = [n for n, spec in cq.params.items() if n not in params and "default" not in spec]
        if missing:
            r.ok, r.error = False, f"{cq_id} needs {missing}, not available"
            return r
        out = await d.bus.call("kg.run_cq", {"cq_id": cq_id, "params": params})
        rounds = [f"{cq_id} {params}: {out.get('sufficiency', out.get('errors'))}"]
        # IORS: walk the CQ's relaxation ladder until sufficient
        if out.get("ok") and not out.get("sufficient") and cq.relax and d.settings.get("ablation.iors", True):
            for name, ladder in cq.relax.items():
                cur = params.get(name, cq.params.get(name, {}).get("default"))
                for val in [v for v in ladder if cur is None or v > cur]:
                    params[name] = val
                    out = await d.bus.call("kg.run_cq", {"cq_id": cq_id, "params": params})
                    rounds.append(f"{name}={val}: {out.get('sufficiency')}")
                    if out.get("sufficient"):
                        break
                if out.get("sufficient"):
                    break
        r.notes.append("IORS: " + " -> ".join(rounds))
        if not out.get("ok"):
            r.ok, r.error = False, "; ".join(out.get("errors", []))
            return r
        summary = (f"{cq_id} ({cq.question}) for {ctx.get('label') or short(req.record or '')}:\n"
                   + (rows_text(out["rows"]) if out["rows"] else "no evidence in the knowledge graph"))
        r.evidence.append(led.add(Evidence(led.new_id("kg"), "kg", summary, cq_id, step.id,
                                           out["rows"], out.get("sparql"))))
        return r
    if pl == "template":                                  # comparison system: no generation at all
        r.notes.append("T2S route: no CQ fits (template only)")
        r.evidence.append(led.add(Evidence(
            led.new_id("kg"), "kg", "No evidence in the knowledge graph: no tested query covers this question.",
            "tested queries only (no CQ fits)", step.id, [], None)))
        return r
    if pl == "hybrid2-trust":
        r.notes.append("T2S route: ptc (no CQ fits)")
        out = await _ptc_run(step, req, ctx, d, r, v2=True)
        return _ptc_evidence(out, step, led, r)
    engine = str(d.settings.get("t2s.engine", "compact"))
    if engine == "compact":
        r = await _compact_text2sparql(step, req, ctx, led, d, r)
        if r.ok or not (d.settings.get("t2s.second_chance", False) and d.core_cqs):
            return r
        r.ok, r.error = True, None
        r.notes.append("compact generator failed; second chance with ffonto-v2 plus")
        return await _ffonto_text2sparql(step, req, ctx, led, d, r)
    if engine == "ptc":
        return await _ptc_text2sparql(step, req, ctx, led, d, r)
    if engine == "ffonto" and d.core_cqs:
        return await _ffonto_text2sparql(step, req, ctx, led, d, r)
    return await _nl_to_sparql(step, req, ctx, led, d, r)


def slot_model(llm, settings, slot: str = "sparql") -> tuple[str | None, str | None]:
    """(provider, model) the MAS uses for a slot: the client's overrides first (e.g. --model), then models.yaml."""
    try:                                    # LLMClient.spec(slot) = models.yaml slot merged with the run's overrides
        spec = llm.spec(slot)
        if isinstance(spec, dict) and spec.get("model"):
            return spec.get("provider", "ollama"), spec["model"]
    except Exception:  # noqa: BLE001 - other clients (tests) fall through
        pass
    for attr in ("slot_overrides", "slots", "slot_config", "overrides", "config"):
        conf = getattr(llm, attr, None)
        if isinstance(conf, dict) and isinstance(conf.get(slot), dict) and conf[slot].get("model"):
            return conf[slot].get("provider", "ollama"), conf[slot]["model"]
    conf = ((getattr(settings, "models", None) or {}).get("slots") or {}).get(slot) or {}
    return conf.get("provider"), conf.get("model")


_PLAN_LIBS: dict[str, dict] = {}


def _plan_library(path: str, loader) -> dict:
    if path not in _PLAN_LIBS:
        _PLAN_LIBS[path] = loader(path)
    return _PLAN_LIBS[path]


async def _ptc_text2sparql(step, req, ctx, led, d: Deps, r: StepResult) -> StepResult:
    """No CQ fits (legacy pipeline): Plan-then-Compile with plan exemplars and word-only linking."""
    out = await _ptc_run(step, req, ctx, d, r, v2=False)
    return _ptc_evidence(out, step, led, r)


async def _link_indexes(d: Deps, r: StepResult, prefixes: dict):
    """Linking version 2 for PtC: concepts by meaning (embedded once per process) and stored names."""
    from ..kg.linking import ValueIndex
    from ..kg.t2s_router import concept_index

    base = ((getattr(d.settings, "models", None) or {}).get("providers", {}).get("ollama", {}) or {}).get(
        "base_url") or "http://localhost:11434"
    cidx = concept_index(d.t2s_catalog, prefixes, base, str(d.settings.get("ptc.embed_model", "bge-m3")),
                         float(d.settings.get("ptc.concept_min_sim", 0.65)), log=r.notes.append)
    if d.value_index is None:
        try:
            raw = await d.bus.call("kg.value_index", {})
        except Exception as e:  # noqa: BLE001 - no value linking; PtC still runs (and says so)
            raw = {"values": {}, "error": f"{e.__class__.__name__}: {e}"[:200]}
        if raw.get("error"):
            r.notes.append(f"value linking unavailable: {raw['error']}")
        else:
            d.value_index = ValueIndex(raw.get("values") or {})
    return cidx, d.value_index


async def _ptc_run(step, req, ctx, d: Deps, r: StepResult, v2: bool = True) -> dict:
    """Plan-then-Compile (kg/ptc_engine.py). The LLM writes a query plan restricted to linked terms, code
    normalises and checks it, finds the joins, writes the SPARQL, checks the answer, repairs once or abstains.
    v2 = the configuration evaluated as `ptc` / `hybrid2-trust` (linking v2, no plan exemplars)."""
    import json as _json

    from ..kg.ptc_engine import client_chat, generate, ollama_chat
    from ..kg.schema_graph import SchemaGraph
    from ..kg.t2s_compact import Catalog

    if d.t2s_catalog is None:
        d.t2s_catalog = Catalog.from_dict(await d.bus.call("kg.schema_catalog", {}))
    if d.schema_graph is None:
        raw = await d.bus.call("kg.schema_graph", {})
        d.schema_graph = (SchemaGraph.from_dict(raw), raw.get("prefixes") or {})
    g, prefixes = d.schema_graph
    given = step.params.get("cq_params", {}) or {}
    gctx = {"record": req.record, "site": ctx.get("site"), "event": given.get("event") or ctx.get("eventCode"),
            "date": given.get("date")}
    window = int(d.settings.get("llm.context_window", 8192))
    share = float(d.settings.get("t2s.budget_share", 0.35))
    provider, model = slot_model(d.llm, d.settings, "sparql")
    constrained = bool(d.settings.get("ptc.constrained", True)) and provider in (None, "ollama") and model
    if constrained:
        base = ((getattr(d.settings, "models", None) or {}).get("providers", {}).get("ollama", {}) or {}).get(
            "base_url") or "http://localhost:11434"
        chat = ollama_chat(base, model, num_ctx=window)
    else:
        chat = client_chat(d.llm, "sparql")

    async def run(q):
        return await d.bus.call("kg.run_sparql", {"query": q})

    hints = step.params.get("hints") or []
    exemplars = None
    if not v2 and bool(d.settings.get("ptc.exemplars", True)):   # legacy: tested plans of the retrieved CQs
        from ..kg.ptc_engine import exemplars_for, load_plan_library

        lib_path = d.settings.root / str(d.settings.get("ptc.plan_library", "eval/ptc_roundtrip.yaml"))
        exemplars = exemplars_for(hints, _plan_library(str(lib_path), load_plan_library), d.t2s_catalog, n=2)
    cidx = vidx = None
    if v2:
        cidx, vidx = await _link_indexes(d, r, prefixes)
    out = await generate(step.params.get("question") or req.question, d.t2s_catalog, g, prefixes, chat, run, gctx,
                         hints=hints, k=int(d.settings.get("ptc.k", 3)), exemplars=exemplars,
                         context_window=window, budget_share=share,
                         max_repairs=int(d.settings.get("t2s.max_repairs", 1)),
                         use_contract=bool(d.settings.get("ptc.contract", True)),
                         concept_index=cidx, value_index=vidx)
    st = out.get("prompt_stats") or {}
    r.notes.append(f"PtC ({out.get('mode_used')}, model {model}, constrained {st.get('constrained')}, linking "
                   f"{'v2' if v2 else 'v1'}{'' if not v2 or cidx else ' without meaning'}): plan prompt "
                   f"≈{st.get('est_tokens')} tokens = {st.get('share_of_window', 0):.0%} of {window}; "
                   f"{len(out.get('attempts', []))} attempt(s)")
    r.notes.append("PTC " + _json.dumps({"plan": out.get("plan"), "selected_rank": out.get("selected_rank"),
                                         "abstained": bool(out.get("abstained")),
                                         "problems": (out.get("problems") or [])[:4]}, ensure_ascii=False)[:1500])
    return out


def _ptc_evidence(out: dict, step, led, r: StepResult,
                  header: str = "Generated query result (no CQ matched)") -> StepResult:
    if not out.get("ok"):
        # abstention is an answer: say what the graph cannot provide, so the writer reports it as a data gap
        r.evidence.append(led.add(Evidence(
            led.new_id("kg"), "kg", "No evidence in the knowledge graph: " + out.get("reason", "")[:300],
            "Plan-then-Compile (abstained)", step.id, {"plan": out.get("plan")}, None)))
        return r
    r.evidence.append(led.add(Evidence(
        led.new_id("kg"), "kg", header + ":\n" +
        (rows_text(out["rows"]) if out["rows"] else "no matching rows in the knowledge graph"),
        "Plan-then-Compile", step.id, out["rows"], out.get("sparql"))))
    return r


async def _compact_text2sparql(step, req, ctx, led, d: Deps, r: StepResult) -> StepResult:
    """No CQ fits: compact text-to-SPARQL (kg/t2s_compact.py) - retrieved cards, pruned rules, compressed
    example, pointer cards, prompt within `t2s.budget_share` of the context window, code-bound context,
    static check, one repair."""
    import json as _json

    from ..kg.t2s_compact import Catalog, generate
    from ..live.geo import bbox_around

    if d.t2s_catalog is None:
        d.t2s_catalog = Catalog.from_dict(await d.bus.call("kg.schema_catalog", {}))
    given = step.params.get("cq_params", {}) or {}
    bbox = None
    if ctx.get("lat") is not None and ctx.get("lon") is not None:
        bbox = bbox_around(float(ctx["lat"]), float(ctx["lon"]), float(ctx.get("hotspot_radius_km") or 10))
    gctx = {"record": req.record, "site": ctx.get("site"), "event": given.get("event") or ctx.get("eventCode"),
            "date": given.get("date"), "bbox": bbox}
    window = int(d.settings.get("llm.context_window", 8192))
    share = float(d.settings.get("t2s.budget_share", 0.35))
    mode = str(d.settings.get("t2s.mode", "write"))

    async def chat(system, user):
        return await d.llm.chat_json("sparql", system, user)

    async def run(q):
        return await d.bus.call("kg.run_sparql", {"query": q})

    out = await generate(step.params.get("question") or req.question, d.t2s_catalog, chat, run, gctx,
                         hints=step.params.get("hints") or [], intent=step.params.get("intent"), mode=mode,
                         context_window=window, budget_share=share,
                         max_repairs=int(d.settings.get("t2s.max_repairs", 1)))
    st = out.get("prompt_stats") or {}
    r.notes.append(f"compact text-to-SPARQL ({out.get('mode_used') or mode}): prompt ≈{st.get('est_tokens')} tokens "
                   f"= {st.get('share_of_window', 0):.0%} of {window}; kept {len(st.get('kept', []))} blocks, "
                   f"dropped {len(st.get('dropped', []))}; {len(out.get('attempts', []))} attempt(s)")
    r.notes.append("T2S " + _json.dumps({"attempts": len(out.get("attempts", [])), "mode": out.get("mode_used"),
                                         "est_tokens": st.get("est_tokens"), "share": st.get("share_of_window"),
                                         "dropped": st.get("dropped", []), "problems": out.get("problems", [])[:4]}))
    if not out.get("ok"):
        r.ok, r.error = False, "compact text-to-SPARQL failed: " + "; ".join(out.get("problems") or [])[:300]
        return r
    r.evidence.append(led.add(Evidence(
        led.new_id("kg"), "kg", "Generated query result (no CQ matched):\n" +
        (rows_text(out["rows"]) if out["rows"] else "no evidence in the knowledge graph"),
        "compact text-to-SPARQL", step.id, out["rows"], out.get("sparql"))))
    return r


async def _core_cq(cq_id, step, req, ctx, led, d: Deps, r: StepResult) -> StepResult:
    """FFOnto CQ01-CQ26 via ffonto-v2: tested query narrowed by record / event / site / date.
    IORS for these CQs = drop the narrowest row filter (date, then site) when nothing matches."""
    out = await _core_cq_query(cq_id, step, req, ctx, d, r)
    return _core_cq_evidence(cq_id, out, step, led, d, r)


async def _core_cq_query(cq_id, step, req, ctx, d: Deps, r: StepResult) -> dict:
    given = step.params.get("cq_params", {}) or {}
    params = {"record": req.record, "event": given.get("event") or ctx.get("eventCode"),
              "site": given.get("site"), "date": given.get("date")}
    params = {k: v for k, v in params.items() if v}
    out = await d.bus.call("kg.run_cq", {"cq_id": cq_id, "params": params})
    rounds = [f"{cq_id} {_short_params(params)}: {out.get('sufficiency', out.get('errors'))}"]
    for drop in ("date", "site"):
        if out.get("ok") and not out.get("rows") and drop in params:
            params.pop(drop)
            out = await d.bus.call("kg.run_cq", {"cq_id": cq_id, "params": params})
            rounds.append(f"without {drop}: {out.get('sufficiency')}")
    r.notes.append("IORS: " + " -> ".join(rounds))
    return out


async def _core_cq_routed(cq_id, step, req, ctx, led, d: Deps, r: StepResult, shape: bool = True) -> StepResult:
    """hybrid2-trust for a tested FFOnto CQ: its result is the answer (empty = "nothing", trusted), except that a
    count / average / extreme / threshold question answered by a multi-row listing is tried with PtC first."""
    from ..kg.t2s_router import has_values, wrong_shape

    out = await _core_cq_query(cq_id, step, req, ctx, d, r)
    q = step.params.get("question") or req.question
    if not out.get("ok") and shape:                     # the CQ failed to run: not a trusted "nothing" -> PtC
        r.notes.append(f"T2S route: ptc (CQ failed: {'; '.join(out.get('errors') or [])[:80]})")
        return _ptc_evidence(await _ptc_run(step, req, ctx, d, r, v2=True), step, led, r)
    if out.get("ok") and shape and bool(d.settings.get("ptc.shape_check", True)) and has_values(out.get("rows")) \
            and wrong_shape(q, out.get("rows")):
        p = await _ptc_run(step, req, ctx, d, r, v2=True)
        if p.get("ok") and has_values(p.get("rows")):
            r.notes.append(f"T2S route: ptc (answer shape: {cq_id} lists {len(out['rows'])} rows for a computed "
                           f"answer)")
            return _ptc_evidence(p, step, led, r, "Generated query result (computed answer; the tested query "
                                                  f"{cq_id} only lists rows)")
        r.notes.append(f"T2S route: cq (answer shape checked, PtC did not answer; {cq_id} kept)")
    elif out.get("ok"):
        r.notes.append("T2S route: " + ("cq" if has_values(out.get("rows")) else "cq (nothing found, trusted)"))
    return _core_cq_evidence(cq_id, out, step, led, d, r)


def _core_cq_evidence(cq_id, out: dict, step, led, d: Deps, r: StepResult) -> StepResult:
    meta = d.core_cqs[cq_id]
    if not out.get("ok"):
        r.ok, r.error = False, "; ".join(out.get("errors", []))
        return r
    applied = ", ".join(f"{k} {v}" for k, v in (out.get("filters") or {}).items()) or "no narrowing"
    summary = (f"{cq_id} ({meta['title']}), {applied}:\n"
               + (rows_text(out["rows"]) if out["rows"] else "no evidence in the knowledge graph"))
    r.evidence.append(led.add(Evidence(led.new_id("kg"), "kg", summary, f"{cq_id} (FFOnto)", step.id,
                                       out["rows"], out.get("sparql"))))
    return r


def _short_params(p: dict) -> dict:
    return {k: (short(v) if isinstance(v, str) else v) for k, v in p.items()}


async def _ffonto_text2sparql(step, req, ctx, led, d: Deps, r: StepResult) -> StepResult:
    """No CQ fits: ffonto-v2 text-to-SPARQL "plus" (context binding, schema linking, template
    adaptation from the nearest CQs, execution feedback)."""
    given = step.params.get("cq_params", {}) or {}
    out = await d.bus.call("kg.text2sparql", {
        "question": step.params.get("question") or req.question, "record": req.record,
        "hints": step.params.get("hints") or [], "date": given.get("date"),
        "event": given.get("event") or ctx.get("eventCode")})
    if not out.get("ok"):
        r.ok, r.error = False, f"text-to-SPARQL failed: {out.get('errors')}"
        return r
    r.notes.append(f"answered with text-to-SPARQL ({out.get('mode')}; hints {step.params.get('hints') or []})")
    r.evidence.append(led.add(Evidence(
        led.new_id("kg"), "kg", "Generated query result (no CQ matched):\n" +
        (rows_text(out["rows"]) if out["rows"] else "no evidence in the knowledge graph"),
        "text-to-SPARQL (FFOnto)", step.id, out["rows"], out.get("sparql"))))
    return r


async def _nl_to_sparql(step, req, ctx, led, d: Deps, r: StepResult) -> StepResult:
    """Fallback when no CQ fits: LLM writes SPARQL, guard checks it, one repair attempt."""
    terms = await d.bus.call("kg.run_sparql", {"query": f"""
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT DISTINCT ?t ?type ?label WHERE {{ GRAPH <{d.settings.graph('ontology')}> {{
          ?t a ?type . OPTIONAL {{ ?t rdfs:label ?label }} FILTER(isIRI(?t)) }} }} LIMIT 400"""})
    vocab = "\n".join(f"{row['t']} ({short(row['type'])})" for row in terms.get("rows", []))
    ns = d.settings.ns
    user = (f"Prefixes: ffonto: <{ns['ffo']}> ffontov: <{ns['ffv']}>\nTerms:\n{vocab}\n\n"
            f"Selected record: {req.record or 'none'}; site: {ctx.get('site') or 'none'}\n"
            f"Question: {step.params.get('question') or req.question}")
    q = (await d.llm.chat_json("sparql", SPARQL_SYSTEM, user)).get("sparql", "")
    out = await d.bus.call("kg.run_sparql", {"query": q})
    if not out.get("ok"):
        r.notes.append(f"SPARQL rejected: {out.get('errors')}; repairing once")
        q = (await d.llm.chat_json("sparql", SPARQL_SYSTEM,
                                   user + f"\n\nYour query:\n{q}\nwas rejected: {out.get('errors')}. Fix it.")).get("sparql", "")
        out = await d.bus.call("kg.run_sparql", {"query": q})
    if not out.get("ok"):
        r.ok, r.error = False, f"LLM SPARQL rejected after repair: {out.get('errors')}"
        return r
    r.notes.append("answered with LLM-written SPARQL (no CQ matched)")
    r.evidence.append(led.add(Evidence(
        led.new_id("kg"), "kg", "LLM-written query result:\n" + (rows_text(out["rows"]) if out["rows"]
                                                                  else "no evidence in the knowledge graph"),
        "guarded LLM SPARQL", step.id, out["rows"], out.get("sparql"))))
    return r


# ============================================================================ RAG
async def rag_agent(step: PlanStep, req: Request, ctx: dict, led: EvidenceLedger, d: Deps) -> StepResult:
    r = StepResult(step.id, "rag", True)
    query = step.params.get("query") or req.question
    if step.params.get("after_hazards") and ctx.get("hazard_types"):
        query += " " + " ".join(re.sub(r"(?<!^)(?=[A-Z])", " ", t) for t in ctx["hazard_types"])
    k = int(d.settings.get("rag.top_k", 6))
    hits = (await d.bus.call("rag.search", {"query": query, "k": k}))["hits"]
    kept = hits
    # CRAG-style grading + one rewrite (IORS for documents)
    if hits and d.settings.get("ablation.iors", True):
        try:
            listing = "\n".join(f"[{h['id']}] {h.get('text', '')[:500]}" for h in hits)
            g = await d.llm.chat_json("rag_grader", RAG_GRADER_SYSTEM, f"Question: {req.question}\n\n{listing}")
            ok_ids = {x["id"] for x in g.get("grades", []) if x.get("relevant")}
            kept = [h for h in hits if h["id"] in ok_ids]
            r.notes.append(f"CRAG: {len(kept)}/{len(hits)} passages relevant")
            if len(kept) < int(d.settings.get("rag.grade_min_relevant", 2)) and g.get("rewrite"):
                more = (await d.bus.call("rag.search", {"query": g["rewrite"], "k": k}))["hits"]
                seen = {h["id"] for h in kept}
                kept += [h for h in more if h["id"] not in seen][: k - len(kept)]
                r.notes.append(f"rewrote query to '{g['rewrite']}'")
        except Exception as e:  # noqa: BLE001 - grading is an optimisation, not required
            r.notes.append(f"grading skipped: {e.__class__.__name__}")
            kept = hits
    for h in kept:
        kind = h.get("kind", "text")
        if kind == "figure":
            ev = Evidence(led.new_id("figure"), "figure",
                          f"Figure from {h.get('source')} p.{h.get('page')}: {h.get('text', '')[:700]}",
                          f"{h.get('source')} p.{h.get('page')}", step.id, h, concepts=h.get("concepts", []))
            if h.get("image_path"):
                try:
                    fig = await d.bus.call("vision.read_figure", {"image_path": h["image_path"], "question": req.question})
                    ev.summary += f"\nRe-read for this question: {fig.get('answer')}"
                except ToolError as e:
                    r.notes.append(f"figure re-read failed: {e}")
            r.evidence.append(led.add(ev))
        else:
            r.evidence.append(led.add(Evidence(
                led.new_id("doc"), "doc", f"{'Table' if kind == 'table' else 'Passage'} from {h.get('source')} "
                f"p.{h.get('page')}: {h.get('text', '')[:900]}", f"{h.get('source')} p.{h.get('page')}",
                step.id, h, concepts=h.get("concepts", []))))
    # ontology facts [O]: definitions and hazard -> action links for concepts in play
    labels = [re.sub(r"(?<!^)(?=[A-Z])", " ", t).lower() for t in ctx.get("hazard_types", [])]
    labels += [w for w in re.findall(r"[a-z]{4,}", req.question.lower())
               if w not in {"what", "which", "should", "does", "about", "there", "with", "near", "from"}][:6]
    if labels:
        rx = "|".join(re.escape(x) for x in dict.fromkeys(labels))
        try:  # ontology facts are a bonus: a failure here must not fail the document step
            o = await d.bus.call("kg.run_sparql", {"query": f"""
                PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
                PREFIX ffonto: <{d.settings.ns['ffo']}>
                SELECT ?c ?label ?def (GROUP_CONCAT(DISTINCT ?al; separator="; ") AS ?actions) WHERE {{
                  ?c skos:prefLabel ?label . OPTIONAL {{ ?c skos:definition ?def }}
                  OPTIONAL {{ ?c ffonto:mitigatedBy/skos:prefLabel ?al }}
                  FILTER(REGEX(STR(?label), "{rx}", "i")) }} GROUP BY ?c ?label ?def LIMIT 12"""})
        except ToolError as e:
            o = {}
            r.notes.append(f"ontology facts lookup failed: {str(e)[:150]}")
        if o.get("ok") and o.get("rows"):
            r.evidence.append(led.add(Evidence(led.new_id("ontology"), "ontology",
                                               "Ontology facts:\n" + rows_text(o["rows"]), "FFOnto vocabulary",
                                               step.id, o["rows"], o.get("sparql"))))
        elif o.get("ok") is False:
            r.notes.append(f"ontology facts query rejected: {o.get('errors')}")
    if not r.evidence:
        r.notes.append("no relevant documents found")
    return r


AGENTS = {"resolve": resolve_agent, "live_data": live_data_agent, "risk": risk_agent, "kg": kg_agent, "rag": rag_agent}
