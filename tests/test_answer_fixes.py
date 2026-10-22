"""fix20: answers that reply to the question (Part B development run diagnosis).

- the FWI evidence carries today's danger class and a code-decided trend direction
- hazards carry their mitigating actions; rules that did not fire become explicit "absent" evidence
- no place / coordinates / record -> the planner asks for a location instead of using a default region
- a record question about satellite data runs the live pipeline
- the verifier never leaves an empty answer
"""
import asyncio
import types

from fakes import ScriptedBus

from wildfire_mas.agents import planner as planner_mod
from wildfire_mas.agents.prompts import RESPONSE_SCHEMAS, SYNTH_SYSTEM
from wildfire_mas.agents.state import EvidenceLedger, PlanStep, Request
from wildfire_mas.agents.synthesis import Answer, Verifier
from wildfire_mas.agents.workers import Deps, live_data_agent, risk_agent
from wildfire_mas.live.trend import trend


class S(dict):
    def get(self, k, default=None):
        return super().get(k, default)


SET = S({"rules.R09_near_km": 10, "ontology.vocab": "http://purl.org/ffonto/vocab#"})


def test_trend_direction_with_dead_band():
    assert trend([62.5, 61.2, 61.2, 62.0, 61.8])["direction"] == "about the same"
    assert trend([60.6, 62.5, 43.5, 43.0, 44.6])["direction"] == "falling"
    assert trend([20, 22, 25, 27, 30])["direction"] == "rising"
    assert trend([30.0, 29.5, 29.0, 28.6, 28.0])["direction"] == "about the same"     # -7 % < 10 %
    assert trend([1, 2])["direction"] == "unknown"


def test_fwi_evidence_states_class_and_trend():
    fwi = {"today": {"date": "2026-10-21", "fwi": 44.6, "ffmc": 90, "dmc": 30, "dc": 300, "isi": 9, "bui": 40,
                     "temp": 31, "rh": 40, "wind": 12, "rain": 0},
           "danger": "VeryHigh", "source": "Open-Meteo",
           "trend": [{"date": f"2026-10-{d}", "fwi": v} for d, v in zip(range(17, 22), [60.6, 62.5, 43.5, 43.0, 44.6])]}
    bus = ScriptedBus({"weather.fwi": fwi})
    d = Deps(bus, None, SET, None, {})
    led = EvidenceLedger()
    ctx = {"lat": 6.12, "lon": 81.12, "label": "Hambantota"}
    r = asyncio.run(live_data_agent(PlanStep(id="s1", agent="live_data", task="t", params={"kind": "fwi"}),
                                    Request("q"), ctx, led, d))
    text = r.evidence[0].summary
    assert "today's fire danger class (from the FWI) is VeryHigh" in text
    assert "FWI trend over the last 5 days" in text and "falling" in text


def test_hazards_carry_actions_and_absent_rules_are_stated():
    hz = [{"rule": "R09", "type": "NearbyActiveFire", "site": "urn:site", "explanation": "1 hotspot 3.8 km away"}]

    def run_cq(args):
        assert args["cq_id"] == "CQL06" and args["params"]["hazard"].endswith("#NearbyActiveFire")
        return {"rows": [{"actionLabel": "monitor fire front"}, {"actionLabel": "alert crews"}]}

    bus = ScriptedBus({"kg.run_rules": {"hazards": hz, "derived": {"R09": 1}, "warnings": []}, "kg.run_cq": run_cq})
    d = Deps(bus, None, SET, None, {})
    led = EvidenceLedger()
    r = asyncio.run(risk_agent(PlanStep(id="s3", agent="risk", task="t", params={}), Request("q"),
                               {"site": "urn:site", "label": "Kandy"}, led, d))
    rule, status = r.evidence[0], r.evidence[1]
    assert rule.safety_critical and "Recommended actions" in rule.summary and "alert crews" in rule.summary
    assert "did not fire" in status.summary and "R10" in status.summary and "R11" in status.summary
    assert status.data["not_fired"] == ["R10", "R11"]           # R09 fired; no selected record -> R12 not asked
    assert not status.safety_critical


def _template(question, intent, **req):
    fake = types.SimpleNamespace(s=S({}), core={})
    return planner_mod.Planner.template(fake, intent, {"intent": intent}, Request(question, **req))


def test_missing_location_asks_instead_of_default_region():
    assert _template("Are there any fires nearby?", "situational_awareness").synthesis == "ask_location"
    assert _template("Is the fire getting closer?", "data_lookup").synthesis == "ask_location"
    assert _template("Are there fires near Kandy?", "situational_awareness", place="Kandy").steps
    assert _template("What is the smoke threshold?", "data_lookup").synthesis != "ask_location"


def test_record_question_about_satellite_runs_live_pipeline():
    plan = _template("Does the satellite data contradict the image?", "data_lookup", record="urn:rec")
    assert {s.agent for s in plan.steps} >= {"resolve", "live_data", "risk"}


def test_every_schema_opens_with_answer_and_prompt_formats():
    assert all(v[0] == "Answer" for k, v in RESPONSE_SCHEMAS.items() if k != "explanation")
    text = SYNTH_SYSTEM.format(sections="Answer, Data gaps", style="x")
    assert 'starts with "Yes" or "No"' in text


def test_enforce_never_returns_empty_answer():
    ans = Answer([{"title": "Answer", "sentences": [{"text": "x", "cites": ["NOPE"]}]}], "llm")
    Verifier.enforce(ans, [])
    assert ans.markdown() and "does not answer this question" in ans.markdown()


def test_hazard_metrics_ignore_denied_hazards():
    from wildfire_mas.evaluation.e2e import HAZARD_PAT, asserted

    assert not asserted("There is no evidence that a fire is spreading.", HAZARD_PAT["SpreadingFire"])
    assert asserted("The fire is spreading: FRP rose from 31 to 53 MW.", HAZARD_PAT["SpreadingFire"])
    assert asserted("There is a nearby active fire, with no rain today.", HAZARD_PAT["NearbyActiveFire"])


def test_record_hazards_kept_and_unevaluated_rules_are_gaps():
    """fix21: an R12 hazard on the image's own site is used; a rule that warned is unknown, not absent."""
    hz = [{"rule": "R12", "type": "SatelliteSceneConflict", "site": "urn:img-site", "explanation": "hotspot 0.4 km"},
          {"rule": "R09", "type": "NearbyActiveFire", "site": "urn:elsewhere", "explanation": "far away site"}]
    bus = ScriptedBus({"kg.run_rules": {"hazards": hz, "derived": {}, "warnings": ["R10 skipped: no FRP history"]},
                       "kg.run_cq": {"rows": [{"actionLabel": "verify on scene"}]}})
    led = EvidenceLedger()
    r = asyncio.run(risk_agent(PlanStep(id="s3", agent="risk", task="t", params={}), Request("q", record="urn:rec/img7"),
                               {"site": "urn:query-site", "record_site": "urn:img-site", "label": "record img7"},
                               led, Deps(bus, None, SET, None, {})))
    kinds = [(e.kind, e.summary) for e in r.evidence]
    assert kinds[0][0] == "rule" and "satellite scene conflict" in kinds[0][1]
    assert not any("far away site" in s for _, s in kinds)
    status = next(e for e in r.evidence if "did not fire" in e.summary)
    assert status.data["not_fired"] == ["R09", "R11"]                  # R10 warned -> unknown, R12 fired
    assert any("could not be evaluated" in s and "R10" in s for _, s in kinds)
    assert any("other sites" in n for n in r.notes)


def test_hazard_advice_gets_its_actions():
    from wildfire_mas.agents.state import Evidence
    from wildfire_mas.agents.synthesis import missing_actions

    ev = [Evidence("R09-1", "rule", "[R09] nearby active fire", "rule", "s3",
                   {"actions": ["Monitor the fire front", "Alert crews in the area"]}, safety_critical=True)]
    ans = Answer([{"title": "Answer", "sentences": [{"text": "Expect a nearby fire; monitor fire front.",
                                                      "cites": ["R09-1"]}]}], "llm")
    assert missing_actions(ans, ev) == ["Alert crews in the area"]          # paraphrase of the first one counts
    Verifier.enforce(ans, ev, "hazard_advice")
    assert "Alert crews in the area" in ans.markdown()
    p = asyncio.run(Verifier().check(Answer([{"title": "Answer", "sentences": [{"text": "x", "cites": ["R09-1"]}]}],
                                            "llm"), ev, "hazard_advice"))
    assert any("recommended actions" in x for x in p)


def test_trend_rule_check_ignores_denied_direction():
    from wildfire_mas.evaluation.e2e import rule_check

    item = {"qtype": "L11", "gold_facts": {"direction": "down"}}
    assert rule_check(item, "No, the fire danger is not rising; it has been falling since 10-18.")
    assert not rule_check(item, "Yes, the fire danger is rising.")
