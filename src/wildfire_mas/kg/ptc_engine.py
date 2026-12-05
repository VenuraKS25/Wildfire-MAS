"""PtC stage 2: the no-CQ fallback, end to end.

  P1 link       (code) question -> candidate classes, properties, concepts (cards of the compact catalog, + the
                       schema graph's 1-hop neighbours); this is the ONLY vocabulary the plan may use
  P2 plan       (LLM)  JSON Query Intent Plan. With Ollama the reply is decoded against a JSON schema whose term
                       fields are enums of the linked terms (constrained decoding); otherwise it is validated after
  P3 search     (code) k query graphs over the schema graph (stage 1)
  P4 compile    (code) SPARQL; context slots ($record, $date, ...) and anchors bound by code (stage 1)
  P5 verify     (code) guard -> execute -> ANSWER CONTRACT (shape, cardinality, anchor, non-empty, sanity);
                       the cheapest candidate that passes wins (execution-guided selection)
  P6 repair     (code + LLM) diagnose WHY nothing passed (which constraint empties the result, which column has
                       no values, ...) and let the model edit the PLAN once
  P7 abstain    nothing passes: "cannot answer this from the knowledge graph", with the diagnosis

LLM budget: one plan call + at most one plan repair (same as the compact generator)."""
from __future__ import annotations

import asyncio
import copy
import difflib
import contextlib
import contextvars
import inspect
import json
import re

from .ptc import ANSWER_TYPES, AGGS, OPS, Plan, PlanError, compile_plan
from .schema_graph import CONCEPT, SchemaGraph, Shortener
from .t2s_compact import Catalog, est_tokens, link_schema

DATE_ATTRS = ("ffonto:observationDate", "ffonto:captureTime", "ffonto:forDate", "ffonto:acquiredAt")
NUMERIC = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")

# ------------------------------------------------------------------------------ rule registry (switches)
# Every code repair and every check has a name, so a replay (wfmas step-eval) can switch rules off one at a time
# or in groups and report what each one fixes, breaks, rightly rejects and wrongly rejects. Core steps (parsing,
# validation of terms, slot binding, the anchor check) have no switch: without them nothing compiles.
RULES = {
    # grounding (before normalisation)
    "ground.context_slots": ("norm", "a written-out selected record / given date becomes the slot"),
    "ground.from_text": ("norm", "drop a condition whose from_text is not in the question"),
    # normalisation
    "norm.from_ref": ("norm", "drop 'from' pointing to no return label"),
    "norm.group_by": ("norm", "group_by term -> its label; unknown dropped"),
    "norm.value_unwrap": ("norm", "a code wrapped in a class name (Class(code), Class/code) -> the code"),
    "norm.value_condition": ("norm", "a whole condition written as a value -> that condition"),
    "norm.class_value": ("norm", "a condition whose value is a class (says nothing) is dropped"),
    "norm.unknown_slot": ("norm", "drop a condition with a slot code does not know"),
    "norm.scheme_under": ("norm", "drop 'under' a concept scheme (= any kind)"),
    "norm.name_relocate": ("norm", "a stored name on the wrong name attribute -> the attribute that stores it"),
    "norm.record_exists": ("norm", "P = $record -> the selected record has P"),
    "norm.literal_key": ("norm", "a literal on an object property -> the target's code/name attribute"),
    "norm.value_snap": ("norm", "a name written differently -> the stored spelling"),
    "norm.count_subject": ("norm", "counting the filtered property -> counting the things that have it"),
    "norm.count_missing_agg": ("norm", "answer_type count without an aggregation -> a real count"),
    "norm.count_quantity_sum": ("norm", "COUNT over a quantity attribute (count/number/quantity) -> SUM"),
    "norm.required_single": ("norm", "the single column of a value/count answer is required"),
    "norm.drop_node_columns": ("norm", "extra node-valued columns dropped when a value column remains"),
    "norm.order_by_attr": ("norm", "order_by names an attribute that is not a column -> add it as a column"),
    "norm.contains_concept": ("norm", "'contains' with a concept value -> 'in'"),
    "norm.superlative_numeric": ("norm", "highest/lowest ordered by a name -> ordered by the plan's numeric column"),
    # checks before compiling (problems -> repair round, then decline)
    "check.unknown_concept": ("check", "a concept that does not exist"),
    "check.concept_use": ("check", "a concept never used with that property in the data"),
    "check.node_returns": ("check", "a column that yields entity nodes, not values"),
    "check.agg_numeric": ("check", "avg/sum/min/max over a node or concept"),
    "check.superlative_order": ("check", "highest/most likely ordered by a name"),
    "check.repeats_condition": ("check", "a column that only repeats a one-value condition"),
    # answer checks after running
    "contract.never_filled": ("contract", "the main column is empty in every row"),
    "contract.agg_empty": ("contract", "an average/maximum over no values"),
    "contract.boolean_closed_world": ("contract", "an empty yes/no is 'no' only if the path has data"),
    "contract.count_zero": ("contract", "a count of 0 is real only if the path has data"),
    "contract.cardinality": ("contract", "count = one row; a value for one record = few rows"),
    "contract.empty": ("contract", "an empty result is not an answer (except yes/no)"),
}
RULES["prompt.term_notes"] = ("prompt", "contrasting notes next to confusable terms (eval/ptc_term_notes.yaml)")
_OFF: contextvars.ContextVar = contextvars.ContextVar("ptc_rules_off", default=frozenset())


_NOTES: dict | None = None


def term_notes(path=None) -> dict:
    """term -> one-line contrasting note, read once from eval/ptc_term_notes.yaml (empty if missing)."""
    global _NOTES
    if _NOTES is None or path:
        from pathlib import Path

        import yaml

        f = Path(path) if path else Path(__file__).resolve().parents[3] / "eval" / "ptc_term_notes.yaml"
        _NOTES = {str(k): str(v) for k, v in (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).items()} \
            if f.exists() else {}
    return _NOTES


def on(name: str) -> bool:
    return name not in _OFF.get()


@contextlib.contextmanager
def rules_off(names):
    """Switch rules off for everything run inside the block (the replay and the ablation use this)."""
    bad = set(names) - set(RULES)
    if bad:
        raise ValueError(f"unknown rule(s): {sorted(bad)}")
    token = _OFF.set(frozenset(names))
    try:
        yield
    finally:
        _OFF.reset(token)

PLAN_SYSTEM = """You turn a question about the FFOnto knowledge graph into a QUERY PLAN (JSON). You never write SPARQL:
code finds how the terms connect and writes the query.

Plan fields:
- "answer_type": list | value | count | boolean | timeseries | ranking
    value = one value per thing asked about; count = how many; boolean = yes/no (an empty result means "no").
- "focus": the class the question is about (from CLASSES).
- "return": the columns of the answer, nothing else. Each item {{"label": a short name, "term": a CLASS (the thing
  itself) or a PROPERTY (its value)}}. For a property whose value is a concept, add "show": "label" to get the
  readable name. Add "required": true for what the question asks; leave it out for context columns.
  "from": "<label>" applies a property to the concept of another item (e.g. the actions that mitigate a hazard type).
  "agg": count | sum | avg | min | max for counts and averages.
- "constraints": ONLY the conditions the question states. {{"term": PROPERTY, "op": =|!=|<|<=|>|>=|in|under|within|
  contains|exists, "value": ..., "from_text": the words of the question the condition comes from}}
    under  = a concept and everything narrower (value: a list of CONCEPTS)
    in     = exactly these concepts or values (a list)
    within = a date range ["YYYY-MM-DD", "YYYY-MM-DD"]
- "group_by", "order_by" [{{"label": ..., "desc": true}}], "limit": only when the question asks for it.
Counting: put "agg": "count" on the thing counted - a CLASS to count things ("how many firefighters"), a PROPERTY
to count different values ("how many kinds"). To pick the highest/lowest/most likely by a value (confidence, FWI),
return that value too and order_by its label (never order by a name or label), with "limit": 1. A name or code (a site name, an event code) goes on the attribute
that holds it (ffonto:siteName, ffonto:eventCode), not on an object property.
Use ONLY terms from the lists below, spelled exactly. Never write an IRI or a record id: the selected record,
site, event and date are bound by code ({slots}).
Reply with the JSON plan only."""

EXAMPLE = """Example (question: "Which fire phenomena are visible in this image?"):
{"answer_type": "list", "focus": "ffonto:ImageRecord",
 "return": [{"label": "phenomenon", "term": "ffonto:hasKind", "show": "label", "required": true}],
 "constraints": [{"term": "ffonto:hasKind", "op": "under", "value": ["ffontov:FirePhenomenonKind"]}]}"""


# ------------------------------------------------------------------------------ P0 plan library (tested plans)
def load_plan_library(path=None) -> dict[str, dict]:
    """The verified plans of the tested CQs (eval/ptc_roundtrip.yaml: each compiles to the CQ's rows on its mapped
    columns). CQs outside the PtC fragment ("out") have no plan."""
    from pathlib import Path

    import yaml

    f = Path(path) if path else Path(__file__).resolve().parents[3] / "eval" / "ptc_roundtrip.yaml"
    if not f.exists():
        return {}
    spec = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    return {cq: v["plan"] for cq, v in spec.items() if isinstance(v, dict) and "plan" in v}


def exemplars_for(hints: list[str], library: dict[str, dict], cat: Catalog | None, exclude=(), n: int = 2) -> list[dict]:
    """Plans of the retrieved CQs, nearest first, as examples to copy and adapt (retrieval at plan level)."""
    out = []
    for h in hints or []:
        if h in exclude or h not in library:
            continue
        card = cat.by_id.get(h) if cat else None
        q = card.text.split(" · ")[1] if card and " · " in card.text else h
        out.append({"cq": h, "question": q, "plan": library[h]})
        if len(out) >= n:
            break
    return out


def plan_terms(plan: dict) -> tuple[list[str], list[str], list[str]]:
    """(classes, properties, concepts) used by a plan dict."""
    cls, props, cons = [plan.get("focus")], [], []
    for r in plan.get("return") or []:
        (props if ":" in str(r.get("term")) and str(r.get("term")).split(":")[1][:1].islower() else cls).append(r["term"])
    for c in plan.get("constraints") or []:
        (props if str(c.get("term")).split(":")[-1][:1].islower() else cls).append(c["term"])
        for v in (c.get("value") if isinstance(c.get("value"), list) else [c.get("value")]):
            if isinstance(v, str) and ":" in v and not v.startswith(("$", "http")):
                cons.append(v)
    return [x for x in cls if x], props, cons


def add_exemplars(linked: dict, exemplars: list[dict], g: SchemaGraph, sh: Shortener, cat: Catalog | None) -> dict:
    """Offer every term of the exemplar plans (first in the ranked property list, so the budget never cuts them):
    constrained decoding must be able to copy an exemplar."""
    if not exemplars:
        return linked
    linked = {**linked, "classes": list(linked["classes"]), "props": list(linked["props"]),
              "concepts": list(linked["concepts"]), "cards": dict(linked["cards"]), "exemplars": exemplars}
    by_canon = {sh.canon(c.id): c for c in (cat.cards if cat else [])}
    head = []
    for ex in exemplars:
        cls, props, cons = plan_terms(ex["plan"])
        for c in map(sh.canon, cls):
            if c in g.classes and c not in linked["classes"]:
                linked["classes"].append(c)
        head += [p for p in map(sh.canon, props) if p in g.attrs or g.is_object(p)]
        for c in map(sh.canon, cons):
            if c not in linked["concepts"]:
                linked["concepts"].append(c)
                if c in by_canon:
                    linked["cards"][c] = by_canon[c].text
        for p in map(sh.canon, props):
            for d in g.domains_of(p):
                if d != CONCEPT and d not in linked["classes"]:
                    linked["classes"].append(d)
    linked["props"] = list(dict.fromkeys(head + linked["props"]))
    linked["exemplar_props"] = list(dict.fromkeys(head))
    linked["classes"] = sorted(set(linked["classes"]))
    return linked


EXEMPLAR_HEAD = ("TESTED PLANS of similar questions (each compiles to a verified query). If one fits the question, "
                 "copy it and change only what the question asks differently (a constraint, a concept, a date); keep "
                 "its return columns. If none fits, write a new plan in the same form.")


def exemplar_block(exemplars: list[dict]) -> str:
    return EXEMPLAR_HEAD + "\n" + "\n".join(
        f"[{e['cq']}] {e['question']}\n{json.dumps(e['plan'], ensure_ascii=False, separators=(',', ':'))}"
        for e in exemplars)


# ------------------------------------------------------------------------------ plan normalisation (code)
COUNT_VALUES = re.compile(r"\b(different|distinct|kinds?|types?|varieties|categories)\b", re.I)
KEY_SUFFIX = ("code", "name", "id", "label", "title")


def _local(t: str) -> str:
    return t.split(":")[-1]


def key_attribute(g: SchemaGraph, cls: str) -> str | None:
    """The attribute that names/identifies instances of cls (eventCode, siteName, ...)."""
    best = None
    for a, doms in g.attrs.items():
        if any(g.compatible(d, cls) for d in doms):
            low = _local(a).lower()
            for rank, suf in enumerate(KEY_SUFFIX):
                if low.endswith(suf) and (best is None or rank < best[0]):
                    best = (rank, a)
    return best[1] if best else None


def normalize_plan(plan: Plan, g: SchemaGraph, sh: Shortener, question: str = "", value_index=None) -> list[str]:
    """Code-side repairs of common, unambiguous plan mistakes (each one is noted)."""
    from .ptc import Con, Ret

    notes = []
    labels = {r.label for r in plan.returns}
    for x in [*plan.returns, *plan.constraints] if on("norm.from_ref") else []:
        if getattr(x, "from_", None) and x.from_ not in labels:
            notes.append(f"'from: {x.from_}' is not a return label: dropped")
            x.from_ = None
    by_term = {sh.canon(r.term): r.label for r in plan.returns}
    gb = [] if on("norm.group_by") else list(plan.group_by)
    for x in plan.group_by if on("norm.group_by") else []:
        if x in labels:
            gb.append(x)
        elif sh.canon(x) in by_term:
            gb.append(by_term[sh.canon(x)])
            notes.append(f"group_by {x} -> label {by_term[sh.canon(x)]}")
        else:
            notes.append(f"group_by {x} is not a return label: dropped")
    plan.group_by = gb
    notes += clean_values(plan, g, sh, value_index)
    written = {sh.canon(c.term) for c in plan.constraints if c.op != "exists"}   # as the model wrote them
    for c in plan.constraints:
        t = sh.canon(c.term)
        vals = c.value if isinstance(c.value, list) else [c.value]
        if on("norm.record_exists") and c.op in ("=", "in") and vals == ["$record"]:   # the record has this property
            c.op, c.value = "exists", None
            notes.append(f"{t} = $record read as: the selected record has {t}")
            continue
        if on("norm.literal_key") and g.is_object(t) and c.op in ("=", "in", "contains", "under") and vals and all(
                isinstance(v, (str, int, float)) and not str(v).startswith("$") and ":" not in str(v)
                and not str(v).startswith("http") for v in vals):
            rng = [r for r in g.ranges_of(t) if r != CONCEPT]
            key = next((k for r in rng for k in [key_attribute(g, r)] if k), None)
            if key:
                notes.append(f"literal {vals} on object property {t} -> {key}")
                c.term = key
                if c.op == "under":                 # a name is not a concept: "under" means "is one of"
                    c.op = "in" if isinstance(c.value, list) else "="
    if value_index is not None and on("norm.value_snap"):   # a name written differently -> the stored one
        for c in plan.constraints:
            t = sh.canon(c.term)
            if t in value_index.values and c.op in ("=", "in", "contains"):
                vals = c.value if isinstance(c.value, list) else [c.value]
                new = [value_index.snap(t, str(v), question) or v if isinstance(v, str) and not v.startswith("$")
                       else v for v in vals]
                if new != vals:
                    notes.append(f"{t}: {vals} -> stored {new}")
                    c.value, c.op = (new if isinstance(c.value, list) else new[0]), ("in" if len(new) > 1 else "=")
    constrained = written | {sh.canon(c.term) for c in plan.constraints if c.op != "exists"}
    for r in plan.returns:                       # counting the property the question filters on counts its values
        t = sh.canon(r.term)                     # (always 1 for "= X"): count the things that have it instead
        if on("norm.count_subject") and r.agg == "count" and t in constrained and t not in g.classes and \
                not COUNT_VALUES.search(question or ""):
            doms = sorted(d for d in g.domains_of(t) if d != CONCEPT)
            f = sh.canon(plan.focus)
            subj = f if any(g.compatible(f, d) for d in doms) else (doms[0] if doms else None)
            if subj:
                notes.append(f"count of {t} values -> count of {subj} that have it")
                r.term = subj
    if on("norm.count_missing_agg") and plan.answer_type == "count" and not any(r.agg for r in plan.returns) \
            and plan.returns:
        cls_ret = next((r for r in plan.returns if sh.canon(r.term) in g.classes), None)
        r0 = plan.returns[0]
        if cls_ret:
            cls_ret.agg = "count"
            notes.append(f"count: counting {cls_ret.term}")
        elif COUNT_VALUES.search(question or ""):
            r0.agg = "count"
            notes.append(f"count: counting different values of {r0.term}")
        else:
            doms = sorted(d for d in g.domains_of(sh.canon(r0.term)) if d != CONCEPT)
            if doms:
                plan.constraints.append(Con(r0.term, "exists", None))
                plan.returns = [Ret(r0.label, doms[0], agg="count")]
                notes.append(f"count: counting the {doms[0]} that have {r0.term}")
            else:
                r0.agg = "count"
    def node_valued(r) -> bool:
        t = sh.canon(r.term)
        return g.is_object(t) and r.show != "iri" and not r.agg and bool(g.ranges_of(t)) \
            and CONCEPT not in g.ranges_of(t)
    if on("norm.drop_node_columns") and any(node_valued(r) for r in plan.returns) and \
            not all(node_valued(r) for r in plan.returns):
        gone = {r.label for r in plan.returns if node_valued(r)}
        plan.returns = [r for r in plan.returns if r.label not in gone]
        plan.order_by = [o for o in plan.order_by if (o.get("label") if isinstance(o, dict) else o) not in gone]
        plan.group_by = [x for x in plan.group_by if x not in gone]
        for x in [*plan.returns, *plan.constraints]:          # a reference to a dropped column goes too
            if getattr(x, "from_", None) in gone:
                x.from_ = None
        notes.append(f"node-valued column(s) {sorted(gone)} dropped (a value column remains)")
    if on("norm.order_by_attr") and plan.order_by:     # ordering by "confidence" without returning it
        from .ptc import Ret as _Ret

        labels_now = {r.label for r in plan.returns}
        for o in plan.order_by:
            lab = o.get("label") if isinstance(o, dict) else o
            if lab and lab not in labels_now:
                cand = [a for a in g.attrs if a.split(":")[-1].lower() == str(lab).split(":")[-1].lower()]
                if cand:
                    plan.returns.append(_Ret(str(lab).split(":")[-1], cand[0]))
                    if isinstance(o, dict):
                        o["label"] = str(lab).split(":")[-1]
                    labels_now.add(str(lab).split(":")[-1])
                    notes.append(f"order_by '{lab}' is not a column: {cand[0]} added as one")
    if on("norm.superlative_numeric") and question and SUPERLATIVE.search(question) and plan.order_by:
        by_label = {r.label: r for r in plan.returns}
        first = plan.order_by[0]
        lab = first.get("label") if isinstance(first, dict) else first
        r0 = by_label.get(lab)
        numeric = [r for r in plan.returns if sh.canon(r.term) in g.attrs and r.show != "label" and not r.agg]
        if r0 is not None and (r0.show == "label" or g.is_object(sh.canon(r0.term))) and numeric:
            low = bool(re.search(r"\b(lowest|minimum|min|smallest|weakest|least)\b", question, re.I))
            plan.order_by = [{"label": numeric[0].label, "desc": not low}]
            plan.limit = plan.limit or 1
            notes.append(f"ordered by the name '{lab}' -> by the value '{numeric[0].label}' "
                         f"({'lowest' if low else 'highest'} first)")
    for r in plan.returns:                       # COUNT of a quantity (ffonto:count = individuals) adds them up
        if on("norm.count_quantity_sum") and r.agg == "count" and sh.canon(r.term) in g.attrs and \
                QUANTITY.search(sh.canon(r.term).split(":")[-1]):
            r.agg = "sum"
            notes.append(f"count over the quantity {r.term} -> sum")
    if on("norm.required_single") and plan.answer_type in ("value", "count") and len(plan.returns) == 1:
        plan.returns[0].required = True
    return notes


QUANTITY = re.compile(r"^(count|number|quantity|amount|numberOf\w*|total)$", re.I)


SUPERLATIVE = re.compile(r"\b(most likely|most probable|highest|lowest|maximum|minimum|max|min|peak|top|best|"
                         r"largest|smallest|strongest|weakest)\b", re.I)


def _content(text: str) -> set[str]:
    from .linking import STOP, tokens

    return {t[:5] for t in tokens(text) if t not in STOP and len(t) > 2}


def ground_constraints(plan: Plan, question: str, ctx: dict) -> list[str]:
    """Before normalisation: (1) a condition that only restates the selected record or the given date becomes the
    slot (bound by code); (2) a condition whose from_text shares no word with the question is dropped - the model
    added it without the question asking (over-constraining). Conditions without from_text are kept."""
    notes, kept, qwords = [], [], _content(question)
    for c in plan.constraints:
        vals = c.value if isinstance(c.value, list) else [c.value]
        if on("ground.context_slots") and ctx.get("record") and any(str(v) == ctx["record"] for v in vals):
            c.value = "$record" if not isinstance(c.value, list) else ["$record"]
            notes.append(f"{c.term}: the selected record written out -> $record")
        if on("ground.context_slots") and ctx.get("date") and vals and \
                all(str(v)[:10] == str(ctx["date"])[:10] for v in vals):
            c.op, c.value = "within", ["$date", "$date"]
            notes.append(f"{c.term}: the given date written out -> $date")
        if on("ground.from_text") and c.text is not None and not (_content(c.text) & qwords) and \
                not str(c.value).startswith(("$", "['$")):
            notes.append(f"dropped {c.term} {c.op} {c.value}: from_text {c.text!r} is not in the question")
            continue
        kept.append(c)
    plan.constraints = kept
    return notes


SLOTS = ("$record", "$site", "$event", "$date")
WRAPPED = re.compile(r"^[A-Za-z][\w-]*:[\w-]+(?:\((.+)\)|/(.+))$")   # ffonto:FireEvent(ev_1), ffonto:Site/X
TERM_EQ = re.compile(r"^([A-Za-z][\w-]*:[\w-]+)\s*=\s*['\"]?(.+?)['\"]?$")   # ffonto:siteName = 'X'


def clean_values(plan: Plan, g: SchemaGraph, sh: Shortener, value_index=None) -> list[str]:
    """Mechanical mistakes in constraint values, repaired by code (each one noted):
    a code wrapped in a class name, a whole condition written as a value, a class written as a value, a slot code
    does not know, 'under' a concept scheme (= any kind), and a stored name put on the wrong name attribute."""
    from .ptc import Con

    notes, kept, extra = [], [], []
    for c in plan.constraints:
        t = sh.canon(c.term)
        vals = c.value if isinstance(c.value, list) else [c.value]
        new = []
        for v in vals:
            if isinstance(v, str):
                m = TERM_EQ.match(v.strip()) if on("norm.value_condition") else None
                if m and (sh.canon(m.group(1)) in g.attrs):
                    extra.append(Con(sh.canon(m.group(1)), "=", m.group(2).strip()))
                    notes.append(f"value {v!r} is a whole condition: -> {m.group(1)} = {m.group(2).strip()!r}")
                    continue
                w = WRAPPED.match(v.strip()) if on("norm.value_unwrap") else None
                if w:
                    inner = (w.group(1) or w.group(2)).strip()
                    notes.append(f"value {v!r} -> {inner!r}")
                    v = inner
            new.append(v)
        if not new and vals:
            continue                                   # the condition was only a disguised other condition
        if on("norm.unknown_slot") and any(isinstance(v, str) and v.startswith("$") and v not in SLOTS for v in new):
            notes.append(f"dropped {t} {c.op} {new}: unknown slot")
            continue
        if on("norm.class_value") and any(isinstance(v, str) and sh.canon(v) in g.classes for v in new) and \
                c.op in ("=", "in", "under"):
            notes.append(f"dropped {t} {c.op} {new}: a class as value says nothing more than 'some ...'")
            continue
        if on("norm.contains_concept") and c.op == "contains" and new and all(
                isinstance(v, str) and re.fullmatch(r"[A-Za-z][\w-]*:[A-Z][\w-]*", v) and sh.canon(v) not in g.classes
                for v in new):
            notes.append(f"{t} contains {new}: a concept is matched exactly -> in")
            c.op = "in"
        if on("norm.scheme_under") and c.op == "under" and \
                all(isinstance(v, str) and v.split(":")[-1].lower().endswith("scheme") for v in new):
            notes.append(f"dropped {t} under {new}: a concept scheme means any kind")
            continue
        if on("norm.name_relocate") and value_index is not None and t in g.attrs and c.op in ("=", "in"):
            lows = {str(v).strip().lower() for v in new if isinstance(v, str)}
            mine = {x.strip().lower() for x in value_index.values.get(t, [])}
            if lows and not lows & mine:
                for a, vs in value_index.values.items():
                    if a != t and lows <= {x.strip().lower() for x in vs}:
                        notes.append(f"{new} is stored under {a}, not {t}: condition moved")
                        c.term, t = a, a
                        break
        c.value = new if isinstance(c.value, list) else (new[0] if new else c.value)
        kept.append(c)
    plan.constraints = kept + extra
    return notes


def sibling_attrs(term: str, g: SchemaGraph) -> list[str]:
    """Attributes named like `term` (meanConfidence -> confidence, maxConfidence): a likely mix-up."""
    words = re.findall(r"[A-Z]?[a-z]+", _local(term))
    if not words:
        return []
    last = words[-1].lower()
    out = [a for a in g.attrs if a != term and _local(a).lower().endswith(last)]
    return sorted(out, key=lambda a: (len(_local(a)), a))[:3]


# ------------------------------------------------------------------------------ P1 linking
def link_terms(question: str, cat: Catalog, g: SchemaGraph, sh: Shortener, hints: list[str] | None = None,
               max_props: int = 80, max_concepts: int = 10, seeds: list[str] | None = None,
               concept_index=None, value_index=None) -> dict:
    """Vocabulary for the plan: the lexically linked cards, then the schema neighbourhood (up to 3 hops) of the
    linked classes and of the seed classes (e.g. the selected record's class), ranked by word overlap with the
    question, distance and path prior (a record -> scene description -> scene entity -> kind is 3 hops)."""
    linked = link_schema(cat, question, hints or [], None, max_schema=18, max_concepts=max_concepts, stored_only=True)
    classes, direct = set(seeds or []), []
    values = value_index.search(question) if value_index is not None else []
    for v in values:                                       # an attribute holding a matched stored name is needed
        if v["attribute"] not in direct:
            direct.append(v["attribute"])
    for c in linked["schema"]:
        t = sh.canon(c.id)
        if c.kind == "class" and t in g.classes:
            classes.add(t)
        elif c.kind == "prop" and (t in g.attrs or g.is_object(t)) and t not in direct:
            direct.append(t)
    for p in direct:                                       # classes the linked properties hang on
        classes |= {d for d in g.domains_of(p) if d != CONCEPT}
        classes |= {r for r in g.ranges_of(p) if r != CONCEPT}
    classes.discard(CONCEPT)
    dist: dict[str, int] = {}                              # property -> hops from the seed classes
    frontier, seen = set(classes), set(classes)
    for hop in (0, 1, 2):
        nxt = set()
        for c in frontier:
            anc = g.ancestors(c) | g.subclasses(c)        # inherited properties and those of subclasses
            for e in g.edges:
                if e.src in anc or (e.dst in anc and e.dst != CONCEPT):
                    dist.setdefault(e.prop, hop)
                    other = e.dst if e.src in anc else e.src
                    if other != CONCEPT and other not in seen:
                        nxt.add(other)
            for a, doms in g.attrs.items():
                if doms & anc:
                    dist.setdefault(a, hop)
        seen |= nxt
        frontier = nxt
    from .t2s_compact import _stems

    qs = _stems(question)
    words = lambda p: _stems(p.split(":")[-1])  # noqa: E731 - camelCase split + 5-letter stems
    ranked = sorted((p for p in dist if p not in direct),
                    key=lambda p: (not (words(p) & qs), dist[p], p in g.attrs, -g.prior.get(p, 0.0), p))
    props = (direct + ranked)[: max(max_props, len(direct))]
    for p in props:                                        # every class a kept property needs is offered
        classes |= {d for d in g.domains_of(p) if d != CONCEPT}
    classes.discard(CONCEPT)
    concepts = [sh.canon(c.id) for c in linked["concepts"]]
    cards = {sh.canon(c.id): c.text for c in [*linked["schema"], *linked["concepts"]]}
    if concept_index is not None:                          # by meaning, merged with the word matches
        by_meaning = [c for c, _ in concept_index.search(question)]
        from .linking import rrf

        by_canon = {sh.canon(c.id): c for c in cat.cards if c.kind == "concept"}
        parents = []                                       # SKOS hierarchy: matched members bring their categories
        frontier = list(dict.fromkeys(by_meaning + concepts[:5]))   # ("which kinds of people" -> Person -> AgentKind)
        for _level in (1, 2):                              # parents and grandparents
            nxt = []
            for c in frontier:
                for b in (by_canon[c].links if c in by_canon else []):
                    pb = sh.canon(b)
                    if pb in by_canon and pb not in parents and pb not in by_meaning:
                        parents.append(pb)
                        nxt.append(pb)
            frontier = nxt
        parents = parents[:4]
        fused = [c for c in rrf(concepts, by_meaning) if c not in parents]
        concepts = fused[: max(0, max_concepts - len(parents))] + parents
        for c in concepts:
            if c not in cards and c in by_canon:
                cards[c] = by_canon[c].text
    all_uses = concept_uses(g, sh, cat)
    return {"classes": sorted(classes), "props": props, "concepts": concepts,
            "uses": {c: sorted(all_uses[c]) for c in concepts if all_uses.get(c)}, "values": values,
            "cards": cards}


def plan_schema(linked: dict) -> dict:
    """JSON schema for constrained decoding: every term is an enum of the linked vocabulary."""
    terms = linked["classes"] + linked["props"]
    scalar = [{"type": "string"}, {"type": "number"}, {"type": "boolean"}]
    return {
        "type": "object",
        "properties": {
            "answer_type": {"enum": list(ANSWER_TYPES)},
            "focus": {"enum": linked["classes"]},
            "focus_typed": {"type": "boolean"},
            "return": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
                "label": {"type": "string", "pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
                "term": {"enum": terms}, "show": {"enum": ["value", "label", "iri"]},
                "required": {"type": "boolean"}, "agg": {"enum": list(AGGS)}, "from": {"type": "string"}},
                "required": ["label", "term"]}},
            "constraints": {"type": "array", "items": {"type": "object", "properties": {
                "term": {"enum": terms}, "op": {"enum": list(OPS)},
                "value": {"anyOf": [*scalar, {"type": "array", "items": {"anyOf": scalar}}]},
                "from": {"type": "string"}, "from_text": {"type": "string"}}, "required": ["term", "op"]}},
            "group_by": {"type": "array", "items": {"type": "string"}},
            "order_by": {"type": "array", "items": {"type": "object", "properties": {
                "label": {"type": "string"}, "desc": {"type": "boolean"}}}},
            "limit": {"type": "integer"},
        },
        "required": ["answer_type", "focus", "return"],
    }


def build_prompt(question: str, linked: dict, g: SchemaGraph, ctx: dict, feedback: str | None = None,
                 previous: dict | None = None, context_window: int = 8192, budget_share: float = 0.35) -> tuple:
    slots = ", ".join(f"${k}" for k in ("record", "site", "event", "date") if ctx.get(k)) or "none in this request"
    system = PLAN_SYSTEM.format(slots=slots)
    budget = int(context_window * budget_share)

    notes = term_notes() if on("prompt.term_notes") else {}

    def prop_line(p):
        note = f" — {notes[p]}" if p in notes else ""
        if p in g.attrs:
            return f"{p}: {' | '.join(sorted(g.attrs[p]))} → value{note}"
        rng = sorted(g.ranges_of(p))
        return f"{p}: {' | '.join(sorted(g.domains_of(p)))} → {' | '.join(rng)}{note}"

    uses = linked.get("uses") or {}

    def concept_line(c):
        ps = sorted(uses.get(c) or [])[:3]
        return linked["cards"].get(c, c) + (f" [value of: {', '.join(ps)}]" if ps else "")

    parts = {"classes": "CLASSES:\n" + "\n".join(linked["cards"].get(c, c) for c in linked["classes"]),
             "props": "PROPERTIES (domain → range):\n" + "\n".join(prop_line(p) for p in linked["props"]),
             "concepts": "CONCEPTS:\n" + "\n".join(concept_line(c) for c in linked["concepts"]),
             "example": exemplar_block(linked["exemplars"]) if linked.get("exemplars") else EXAMPLE}
    if linked.get("values"):                     # stored spellings of the names in the question
        parts["values"] = "NAMES STORED IN THE DATA (write them exactly like this):\n" + "\n".join(
            f'{v["attribute"]} = "{v["value"]}"' for v in linked["values"][:6])
    order = ["classes", "props", "values", "example", "concepts"] if linked.get("exemplars") else \
        ["classes", "props", "values", "concepts", "example"]
    blocks = [(k, parts[k]) for k in order if k in parts]
    ctx_line = []
    if ctx.get("record"):
        ctx_line.append(f"A record is selected ({ctx.get('record_class') or 'a data record'}); it is bound by code.")
    if ctx.get("date"):
        ctx_line.append("A date is given; it is bound by code.")
    tail = ("\n".join(ctx_line) + "\n" if ctx_line else "") + f"Question: {question}"
    if feedback:
        tail += (f"\n\nYour previous plan:\n{json.dumps(previous, ensure_ascii=False)}\n"
                 f"It did not work. Fix the PLAN:\n{feedback}")
    used = est_tokens(system) + est_tokens(tail)
    kept, dropped = [], []
    for name, text in blocks:                               # drop the example, then concepts, if over budget
        if used + est_tokens(text) <= budget or name in ("classes", "props", "values"):
            kept.append(text)
            used += est_tokens(text)
        else:
            dropped.append(name)
    # still over budget: drop the lowest-ranked properties (the list is ranked; keep at least 12)
    props = list(linked["props"])
    trimmed = 0
    floor = max(12, sum(1 for p in props if p in (linked.get("exemplar_props") or ())))
    while used > budget and len(props) > floor:
        p = props.pop()
        used -= est_tokens(prop_line(p)) + 1
        trimmed += 1
    if trimmed:
        kept[1] = "PROPERTIES (domain → range):\n" + "\n".join(prop_line(p) for p in props)
        dropped.append(f"{trimmed} lowest-ranked properties")
    user = "\n\n".join(kept + [tail])
    stats = {"est_tokens": est_tokens(system) + est_tokens(user), "budget_tokens": budget,
             "share_of_window": round((est_tokens(system) + est_tokens(user)) / context_window, 3),
             "dropped": dropped, "terms": len(linked["classes"]) + len(props),
             "concepts": len(linked["concepts"]), "props_offered": props}
    return system, user, stats


# ------------------------------------------------------------------------------ plan checks (before compiling)
def concept_uses(g: SchemaGraph, sh: Shortener, cat: Catalog | None) -> dict[str, set[str]]:
    """concept -> properties it (or a narrower concept) is a value of in the data. Empty without data rows."""
    if not g.concept_use:
        return {}
    children: dict[str, set[str]] = {}
    for card in (cat.cards if cat else []):
        if card.kind == "concept":
            for b in card.links:
                children.setdefault(sh.canon(b), set()).add(sh.canon(card.id))
    direct = {sh.canon(c): set(ps) for c, ps in g.concept_use.items()}
    out: dict[str, set[str]] = {}

    def walk(c: str, seen: set[str]) -> set[str]:
        if c in out:
            return out[c]
        acc = set(direct.get(c, set()))
        for ch in children.get(c, set()) - seen:
            acc |= walk(ch, seen | {ch})
        out[c] = acc
        return acc

    for c in set(direct) | set(children) | {x for v in children.values() for x in v}:
        walk(c, {c})
    return out


def check_plan(plan: Plan, linked: dict, g: SchemaGraph, sh: Shortener, cat: Catalog | None,
               question: str = "") -> list[str]:
    probs = plan.validate(g, sh)
    by_label = {r.label: r for r in plan.returns}
    for r in plan.returns if on("check.agg_numeric") else []:   # avg/sum/min/max need numbers, not nodes/concepts
        if r.agg in ("avg", "sum", "min", "max") and (sh.canon(r.term) in g.classes or g.is_object(sh.canon(r.term))):
            probs.append(f"'{r.label}': {r.agg} needs a numeric property, not {r.term}")
    parents = {sh.canon(b) for card in (cat.cards if cat else []) if card.kind == "concept" for b in card.links}

    def one_value(c) -> bool:                   # "under" a concept with nothing narrower is just "="
        vals = c.value if isinstance(c.value, list) else [c.value]
        if len(vals) != 1:
            return False
        return c.op in ("=", "in") or (c.op == "under" and isinstance(vals[0], str)
                                       and sh.canon(vals[0]) not in parents)
    fixed = {sh.canon(c.term) for c in plan.constraints if one_value(c)}
    for r in plan.returns if on("check.repeats_condition") else []:   # returning what it filters on repeats it
        t = sh.canon(r.term)
        if not r.agg and t in fixed and t not in g.classes:
            doms = set(g.domains_of(t))
            sibs = [p for p in linked["props"] if p != t and g.is_object(p) and CONCEPT in g.ranges_of(p)
                    and doms & set(g.domains_of(p))][:3]
            probs.append(f"'{r.label}' only repeats the condition on {r.term}: return another property of the same "
                         f"thing" + (f" (e.g. {' or '.join(sibs)} with show label)" if sibs else ""))
    if on("check.superlative_order") and question and SUPERLATIVE.search(question):
        for o in plan.order_by:
            r = by_label.get(o.get("label") if isinstance(o, dict) else o)
            if r and (r.show == "label" or g.is_object(sh.canon(r.term))):
                probs.append(f"ordering by '{r.label}' sorts names, not values: for the highest/most likely, "
                             f"return the numeric value (e.g. a confidence or index) and order_by that label")
    uses = concept_uses(g, sh, cat)
    allowed = set(linked["classes"]) | set(linked["props"])
    known_concepts = {sh.canon(t) for t in (cat.known_terms() if cat else set())} | set(linked["concepts"])
    for c in plan.constraints:
        if c.op in ("in", "under"):
            for v in (c.value if isinstance(c.value, list) else [c.value]):
                if on("check.unknown_concept") and isinstance(v, str) and ":" in v and \
                        not v.startswith(("$", "http")) and sh.canon(v) not in known_concepts:
                    close = difflib.get_close_matches(sh.canon(v), sorted(known_concepts), n=2, cutoff=0.6)
                    probs.append(f"unknown concept {v}" + (f"; did you mean {' or '.join(close)}?" if close else ""))
        if on("check.concept_use") and uses and c.op in ("in", "under", "=") and g.is_object(sh.canon(c.term)):
            prop = sh.canon(c.term)
            for v in (c.value if isinstance(c.value, list) else [c.value]):
                if not (isinstance(v, str) and ":" in v and not v.startswith(("$", "http"))):
                    continue
                cv = sh.canon(v)
                if cv in uses and prop not in uses[cv]:
                    other = sorted(uses[cv])[:3]
                    probs.append(f"{cv} is never a value of {prop} in the data"
                                 + (f"; it is used with {' or '.join(other)}" if other else ""))
    def _node(r) -> bool:
        t = sh.canon(r.term)
        return g.is_object(t) and r.show != "iri" and not r.agg and bool(g.ranges_of(t)) \
            and CONCEPT not in g.ranges_of(t)
    only_nodes = bool(plan.returns) and all(_node(r) for r in plan.returns)
    for r in plan.returns if on("check.node_returns") and only_nodes else []:
        t = sh.canon(r.term)
        if g.is_object(t) and r.show != "iri" and not r.agg:
            rng = g.ranges_of(t)
            if rng and CONCEPT not in rng:
                probs.append(f"'{r.label}' returns {' | '.join(sorted(rng))} nodes (identifiers only): return one of "
                             f"their properties instead (e.g. their kind with show label)")
    for c in plan.constraints:
        if isinstance(c.value, str) and c.value.startswith("$") and c.value not in ("$record", "$site", "$event",
                                                                                      "$date"):
            probs.append(f"unknown slot {c.value}")
    for p in list(probs):
        m = re.search(r"unknown (?:constraint )?term (\S+)", p)
        if m:
            close = difflib.get_close_matches(sh.canon(m.group(1)), sorted(allowed), n=2, cutoff=0.6)
            if close:
                probs[probs.index(p)] = p + f"; did you mean {' or '.join(close)}?"
    return probs


def bind_slots(plan: Plan, g: SchemaGraph, sh: Shortener, ctx: dict) -> list[str]:
    """Code-side context binding at plan level: the selected record and the date are always used."""
    notes = []
    seen, kept = set(), []
    for c in plan.constraints:                       # "$date" equality on a dateTime -> the whole day
        vals = c.value if isinstance(c.value, list) else [c.value]
        if c.op in ("=", "in") and vals and all(v == "$date" for v in vals):
            c.op, c.value = "within", ["$date", "$date"]
            notes.append(f"{c.term} = $date read as the whole day")
        key = (sh.canon(c.term), c.op, c.from_, json.dumps(c.value, sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        kept.append(c)
    plan.constraints[:] = kept
    terms = [sh.canon(x.term) for x in [*plan.returns, *plan.constraints]] + [sh.canon(plan.focus)]
    rec_cls = ctx.get("record_class")
    if ctx.get("record") and rec_cls:
        if not any(t in g.classes and g.compatible(t, rec_cls) for t in terms) and \
                not any(d for t in terms for d in g.domains_of(t) if g.compatible(d, rec_cls)) and \
                not g.compatible(sh.canon(plan.focus), rec_cls):
            plan.constraints.append(_con(rec_cls, "exists", None))
            notes.append(f"record node {rec_cls} added (a record is selected)")
    if ctx.get("date") and not any(c.op == "within" for c in plan.constraints):
        for a in DATE_ATTRS:
            if a in g.attrs and any(g.compatible(d, cls) for d in g.attrs[a]
                                    for cls in [sh.canon(plan.focus), rec_cls] if cls):
                plan.constraints.append(_con(a, "within", ["$date", "$date"]))
                notes.append(f"date bound on {a}")
                break
    return notes


def _con(term, op, value):
    from .ptc import Con

    return Con(term, op, value)


# ------------------------------------------------------------------------------ P5 answer contract
def contract(plan: Plan, cand, rows: list[dict], ctx: dict) -> list[str]:
    probs = []
    labels = [r.label for r in plan.returns]
    anchored = bool(ctx.get("record") or ctx.get("date") or ctx.get("site") or ctx.get("event"))
    if rows:
        missing = [x for x in labels if all(x not in r for r in rows)]
        req = {r.label for r in plan.returns if r.required or r.agg}
        if set(missing) & req:
            probs.append(f"shape: required column(s) {sorted(set(missing) & req)} never bound")
    if rows and on("contract.never_filled"):   # the main answer column (first or required) is empty everywhere
        main = [p for i, p in enumerate(plan.returns) if (i == 0 or p.required) and not p.agg]
        empty = [p.label for p in main if all(str(r.get(p.label) or "") == "" for r in rows)]
        if empty:
            probs.append(f"shape: column(s) {empty} are never filled here: use another property")
    n = len(rows)
    t = plan.answer_type
    if not on("contract.cardinality"):
        pass
    elif t == "count" and not plan.group_by and n != 1:
        probs.append(f"cardinality: answer_type count expects 1 row, got {n}")
    elif t == "value" and anchored and n > 10:
        probs.append(f"cardinality: answer_type value for one record/date gave {n} rows (missing anchor or "
                     f"aggregation?)")
    if t != "boolean" and n == 0 and on("contract.empty"):
        probs.append("empty: the query returned no rows")
    hidden = [k for r in rows for k in r if k.startswith("_n_")]
    if on("contract.agg_empty") and rows and hidden and all(str(r.get(k, "0")) in ("0", "") for r in rows
                                                            for k in hidden):
        probs.append("empty: nothing matched, so the average/maximum is over no values")
    if ctx.get("record") and not any(f"<{ctx['record']}>" in ln for ln in cand.sparql.splitlines()):
        probs.append("anchor: a record is selected but the query does not use it")
    for note in cand.notes:
        if "no record node" in note:
            probs.append(f"anchor: {note}")
    for r in plan.returns:                                  # sanity of aggregates
        if r.agg == "count":
            for row in rows:
                v = str(row.get(r.label, "0"))
                if NUMERIC.match(v) and float(v) < 0:
                    probs.append(f"sanity: negative count in {r.label}")
                    break
    return probs


# ------------------------------------------------------------------------------ P6 diagnosis
async def diagnose(plan: Plan, g: SchemaGraph, prefixes: dict, run, ctx: dict, max_runs: int = 8) -> list[str]:
    """Why does the plan give nothing? Re-run variants with one condition removed (why-not analysis)."""
    found, runs = [], 0
    sh_canon = Shortener(prefixes).canon

    async def rows_of(p: Plan) -> int | None:
        nonlocal runs
        if runs >= max_runs:
            return None
        runs += 1
        try:
            c = compile_plan(p, g, prefixes, k=1, context=ctx)[0]
            res = run(c.sparql)
            res = await res if inspect.isawaitable(res) else res
            if not res.get("ok"):
                if any("timeout" in str(e).lower() for e in res.get("errors") or []):
                    runs = max_runs                    # the endpoint is struggling: stop the why-not runs
                return None
            return len(res.get("rows") or [])
        except PlanError:
            return None

    for i, c in enumerate(plan.constraints):
        p2 = copy.deepcopy(plan)
        p2.constraints.pop(i)
        n = await rows_of(p2)
        if n:
            sib = sibling_attrs(sh_canon(c.term), g)
            found.append(f"constraint {c.term} {c.op} {c.value} removes all rows ({n} rows without it)"
                         + (f"; did you mean {' or '.join(sib)}?" if sib else ""))
    for i, r in enumerate(plan.returns):
        if r.required and not r.agg and not (r.term in g.classes):
            p2 = copy.deepcopy(plan)
            p2.returns[i].required = False
            n = await rows_of(p2)
            if n:
                sib = sibling_attrs(sh_canon(r.term), g)
                found.append(f"no values for {r.term} ('{r.label}') here: make it optional or use another property"
                             + (f" ({' or '.join(sib)}?)" if sib else ""))
    return found or ["nothing in the knowledge graph matches the plan, even with single conditions removed"]


async def check_answer(plan: Plan, c, res: dict, ctx: dict, g: SchemaGraph, prefixes: dict, run, k: int = 3,
                       rank: int = 1, use_contract: bool = True) -> list[str]:
    """All checks on one executed candidate (the live loop and the replay use this same function)."""
    rows = res.get("rows") or [] if res.get("ok") else []
    if not res.get("ok"):
        return [f"GraphDB rejected it: {'; '.join(res.get('errors') or [])[:200]}"]
    if not use_contract:
        return [] if rows or plan.answer_type == "boolean" else ["empty: the query returned no rows"]
    cprobs = contract(plan, c, rows, ctx)
    if not cprobs and plan.answer_type == "boolean" and not rows and on("contract.boolean_closed_world"):
        cprobs = await closed_world(plan, g, prefixes, run, ctx, k, rank)
    counts = [r.label for r in plan.returns if r.agg == "count"]
    if not cprobs and counts and rows and not plan.group_by and on("contract.count_zero") and \
            all(str(rows[0].get(x, "0")) == "0" for x in counts):
        cw = await closed_world(plan, g, prefixes, run, ctx, k, rank)       # a real zero needs data on the path
        cprobs = [p.replace("an empty yes/no", "a count of 0") for p in cw]
    return cprobs


def prepare_plan(raw: dict, question: str, ctx: dict, linked: dict, g: SchemaGraph, sh: Shortener,
                 cat: Catalog | None, value_index=None) -> tuple:
    """Raw plan -> (plan, notes, problems): grounding, normalisation, slot binding and the checks (all switchable
    rules apply). The live loop and the replay share it."""
    plan = Plan.from_dict(raw)
    notes = (ground_constraints(plan, question, ctx) + normalize_plan(plan, g, sh, question, value_index)
             + bind_slots(plan, g, sh, ctx))
    return plan, notes, check_plan(plan, linked, g, sh, cat, question)


async def closed_world(plan: Plan, g: SchemaGraph, prefixes: dict, run, ctx: dict, k: int = 3,
                       rank: int = 1) -> list[str]:
    """An empty yes/no result means "no" only if the path itself has data for the selected record/date:
    re-run the plan with its conditions removed (slot anchors and record nodes kept)."""
    def anchor(c) -> bool:
        vals = c.value if isinstance(c.value, list) else [c.value]
        return c.op == "exists" or any(isinstance(v, str) and v.startswith("$") for v in vals)

    p2 = copy.deepcopy(plan)
    p2.constraints = [c for c in p2.constraints if anchor(c)]
    if len(p2.constraints) == len(plan.constraints):
        base = 0                                      # nothing to remove: the path alone was empty
    else:
        try:
            cands = compile_plan(p2, g, prefixes, k=k, context=ctx)
            c = cands[min(rank, len(cands)) - 1]
            res = run(c.sparql if re.search(r"\bLIMIT\s+\d+\s*$", c.sparql) else c.sparql.rstrip() + "\nLIMIT 1")
            res = await res if inspect.isawaitable(res) else res
            if not res.get("ok") and any("timeout" in str(e).lower() for e in res.get("errors") or []):
                return ["timeout: the yes/no check without conditions was too expensive"]
            rows2 = res.get("rows") or [] if res.get("ok") else []
            counts = [r.label for r in p2.returns if r.agg == "count"]
            if counts and rows2:                      # a COUNT always gives one row: read the number
                v = str(rows2[0].get(counts[0], "0"))
                base = float(v) if NUMERIC.match(v) else 0
            else:
                base = len(rows2)
        except PlanError:
            base = 0
    if base:
        return []
    return ["empty: no data on this path for the selected record/date (an empty yes/no would be a guess)"]


# ------------------------------------------------------------------------------ the loop
async def generate(question: str, cat: Catalog, g: SchemaGraph, prefixes: dict, chat, run, ctx: dict,
                   hints: list[str] | None = None, k: int = 3, context_window: int = 8192,
                   budget_share: float = 0.35, max_repairs: int = 1, use_contract: bool = True,
                   exemplars: list[dict] | None = None, concept_index=None, value_index=None) -> dict:
    """chat(system, user, schema) -> {"plan": dict, "constrained": bool, "usage": {...}}
    run(sparql) -> {"ok", "rows", "errors"} (sync or async).
    Returns {ok, abstained, sparql, rows, plan, attempts, prompt_stats, problems, mode_used}."""
    sh = Shortener(prefixes)
    ctx = dict(ctx)
    if ctx.get("record") and not ctx.get("record_class"):
        ctx["record_class"] = await record_class(ctx["record"], g, sh, run)
    linked = link_terms(question, cat, g, sh, hints, seeds=[ctx["record_class"]] if ctx.get("record_class") else None,
                        concept_index=concept_index, value_index=value_index)
    linked = add_exemplars(linked, exemplars or [], g, sh, cat)
    schema = None
    attempts, feedback, previous = [], None, None
    for attempt in range(max_repairs + 1):
        system, user, stats = build_prompt(question, linked, g, ctx, feedback, previous, context_window, budget_share)
        # the constrained-decoding enum offers exactly the properties shown in the prompt
        schema = plan_schema({**linked, "props": stats.pop("props_offered")})
        try:
            reply = chat(system, user, schema)
            reply = await reply if inspect.isawaitable(reply) else reply
        except Exception as e:  # noqa: BLE001
            reply = {"plan": {}, "error": f"{e.__class__.__name__}: {str(e)[:150]}"}
        raw = reply.get("plan") or {}
        stats.update(constrained=bool(reply.get("constrained")), usage=reply.get("usage"))
        problems, chosen, runs = [], None, []
        try:
            plan, notes, problems = prepare_plan(raw, question, ctx, linked, g, sh, cat, value_index)
            if not problems:
                cands = compile_plan(plan, g, prefixes, k=k, context=ctx)
                for i, c in enumerate(cands, 1):
                    res = run(c.sparql)
                    res = await res if inspect.isawaitable(res) else res
                    rows = res.get("rows") or [] if res.get("ok") else []
                    cprobs = await check_answer(plan, c, res, ctx, g, prefixes, run, k, i, use_contract)
                    runs.append({"rank": i, "cost": c.cost, "rows": len(rows), "problems": cprobs})
                    if not cprobs:
                        chosen = (c, rows, i)
                        break
                if chosen is None:
                    problems = [f"candidate {r['rank']}: {'; '.join(r['problems'])}" for r in runs]
                    if all(any(p.startswith("empty") for p in r["problems"]) for r in runs):
                        problems += await diagnose(plan, g, prefixes, run, ctx)
        except PlanError as e:
            problems = [str(e)]
            notes = []
        attempts.append({"attempt": attempt + 1, "plan": raw, "notes": notes if raw else [], "candidates": runs,
                         "problems": problems, **stats})
        if chosen:
            c, rows, rank = chosen
            rows = [{k: v for k, v in r.items() if not k.startswith("_n_")} for r in rows]
            return {"ok": True, "abstained": False, "sparql": c.sparql, "rows": rows, "plan": raw,
                    "attempts": attempts, "prompt_stats": stats, "problems": [], "selected_rank": rank,
                    "exemplars": [e["cq"] for e in exemplars or []],
                    "mode_used": f"ptc{'' if attempt == 0 else '+repair'}"}
        feedback = "\n".join(f"- {p}" for p in problems[:8])
        previous = raw
    reason = "; ".join(attempts[-1]["problems"][:3])[:300]
    return {"ok": False, "abstained": True, "sparql": None, "rows": [], "plan": attempts[-1]["plan"],
            "attempts": attempts, "prompt_stats": attempts[-1], "problems": attempts[-1]["problems"],
            "reason": f"cannot answer this from the knowledge graph: {reason}", "mode_used": "ptc-abstain",
            "exemplars": [e["cq"] for e in exemplars or []]}


async def record_class(record: str, g: SchemaGraph, sh: Shortener, run) -> str | None:
    """Most specific schema class of the selected record (ImageRecord, AudioRecord, WeatherRecord, ...)."""
    try:
        res = run(f"SELECT DISTINCT ?t WHERE {{ <{record}> a ?t }}")
        res = await res if inspect.isawaitable(res) else res
    except Exception:  # noqa: BLE001
        return None
    types = [sh(r.get("t")) or sh.canon(str(r.get("t"))) for r in res.get("rows") or []]
    types = [t for t in types if t in g.classes]
    best = [t for t in types if not any(o != t and g.is_a(o, t) for o in types)]
    return sorted(best)[0] if best else None


# ------------------------------------------------------------------------------ LLM adapters
def ollama_chat(base_url: str, model: str, timeout: int = 180, num_ctx: int | None = None):
    """Constrained decoding with Ollama's `format` = JSON schema (falls back to plain JSON mode if refused)."""
    import requests

    base = base_url.rstrip("/").removesuffix("/v1")

    def call(system, user, schema):
        body = {"model": model, "stream": False, "options": {"temperature": 0, **({"num_ctx": num_ctx} if num_ctx
                                                                                  else {})},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "format": schema}
        r = requests.post(f"{base}/api/chat", json=body, timeout=timeout)
        constrained = True
        if r.status_code >= 400:                          # older Ollama: no schema support
            body["format"], constrained = "json", False
            r = requests.post(f"{base}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
        j = r.json()
        try:
            plan = json.loads(j["message"]["content"])
        except (KeyError, json.JSONDecodeError):
            plan = {}
        return {"plan": plan, "constrained": constrained,
                "usage": {"prompt_tokens": j.get("prompt_eval_count"), "completion_tokens": j.get("eval_count")}}

    async def achat(system, user, schema):
        return await asyncio.to_thread(call, system, user, schema)

    return achat


def client_chat(llm, slot: str = "sparql"):
    """The MAS LLM client (JSON mode, no schema): the plan is validated after decoding instead."""
    async def achat(system, user, schema):
        return {"plan": await llm.chat_json(slot, system, user), "constrained": False}

    return achat
