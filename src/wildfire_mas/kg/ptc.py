"""Plan-then-Compile (PtC): Query Intent Plan -> query graph (path search) -> SPARQL (compiler).

The LLM (stage 2) will only write the PLAN: what is asked. Code decides how it connects (path search over the
schema graph) and how it is written (this compiler). Stage 1 = plan model, path search, compiler; validated by
compiling plans of the tested CQs and comparing their rows with the original queries (wfmas ptc-roundtrip).

PLAN (JSON)
{
  "answer_type": "list" | "value" | "count" | "boolean" | "timeseries" | "ranking",
  "focus": "ffonto:ImageRecord",              # the class the question is about (one node per class)
  "focus_typed": false,                       # add ?focus a <focus> (otherwise the joins decide)
  "return": [                                 # SELECT clause, in this order, nothing else
    {"label": "record", "term": "ffonto:ImageRecord"},                  # a class -> that node itself
    {"label": "kind", "term": "ffonto:hasKind", "show": "label"},       # concept-valued -> skos:prefLabel
    {"label": "conf", "term": "ffonto:confidence", "required": true},   # datatype property -> value
    {"label": "action", "term": "ffonto:mitigatedBy", "from": "kind", "show": "label"},  # chained from another item
    {"label": "n", "term": "ffonto:SceneEntity", "agg": "count"}
  ],
  "constraints": [
    {"term": "ffonto:hasKind", "op": "under", "value": ["ffontov:AgentKind"]},     # skos:broader* (narrower incl.)
    {"term": "sosa:observedProperty", "op": "in", "value": ["ffontov:SmokeColour"]},
    {"term": "ffonto:confidence", "op": ">=", "value": 0.5},
    {"term": "ffonto:observationDate", "op": "within", "value": ["$date", "$date"]},
    {"term": "ffonto:captionText", "op": "contains", "value": "smoke"}
  ],
  "group_by": [], "order_by": [{"label": "conf", "desc": true}], "limit": null
}
Values starting with "$" are context slots ($record, $site, $event, $date): code fills them, never the model.

SUPPORTED FRAGMENT: one node per class (a tree over the schema graph), conjunctive patterns, OPTIONAL attributes and
OPTIONAL branches, filters, concept hierarchy, aggregation / grouping / ordering. NOT supported: UNION, negation
(FILTER NOT EXISTS), sub-queries, computed columns (BIND/IF), two nodes of the same class, variable predicates."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema_graph import CONCEPT, SchemaGraph, Shortener

ANSWER_TYPES = ("list", "value", "count", "boolean", "timeseries", "ranking")
OPS = ("=", "!=", "<", "<=", ">", ">=", "in", "under", "within", "contains", "exists")
AGGS = ("count", "sum", "avg", "min", "max", "sample")
SLOTS = ("$record", "$site", "$event", "$date")


class PlanError(ValueError):
    pass


@dataclass
class Ret:
    label: str
    term: str
    show: str = "value"          # value | label | iri
    required: bool = False
    agg: str | None = None
    from_: str | None = None


@dataclass
class Con:
    term: str
    op: str
    value: object
    from_: str | None = None
    text: str | None = None          # "from_text": the words of the question this condition comes from


@dataclass
class Plan:
    answer_type: str
    focus: str
    returns: list[Ret]
    constraints: list[Con] = field(default_factory=list)
    focus_typed: bool = False
    group_by: list[str] = field(default_factory=list)
    order_by: list[dict] = field(default_factory=list)
    limit: int | None = None

    @staticmethod
    def from_dict(d: dict) -> "Plan":
        try:
            rets = [Ret(r["label"], r["term"], r.get("show", "value"), bool(r.get("required", False)), r.get("agg"),
                        r.get("from")) for r in d.get("return") or []]
            cons = [Con(c["term"], c["op"], c.get("value"), c.get("from"), c.get("from_text"))
                    for c in d.get("constraints") or []]
            return Plan(d.get("answer_type", "list"), d["focus"], rets, cons, bool(d.get("focus_typed", False)),
                        list(d.get("group_by") or []), list(d.get("order_by") or []), d.get("limit"))
        except (KeyError, TypeError) as e:
            raise PlanError(f"malformed plan: {e}") from e

    def validate(self, g: SchemaGraph, sh: Shortener) -> list[str]:
        """Problems with the plan itself (unknown terms, bad ops, broken references) before any search."""
        p = []
        if self.answer_type not in ANSWER_TYPES:
            p.append(f"answer_type {self.answer_type!r} not in {ANSWER_TYPES}")
        if sh.canon(self.focus) not in g.classes:
            p.append(f"focus {self.focus} is not a class")
        if not self.returns:
            p.append("no return columns")
        labels = [r.label for r in self.returns]
        if len(set(labels)) != len(labels):
            p.append("duplicate return labels")
        for r in self.returns:
            t = sh.canon(r.term)
            if not (t in g.classes or t in g.attrs or g.is_object(t)):
                p.append(f"unknown term {r.term}")
            if r.agg and r.agg not in AGGS:
                p.append(f"unknown aggregate {r.agg}")
            if r.show not in ("value", "label", "iri"):
                p.append(f"show must be value, label or iri ({r.label})")
            if r.from_ and r.from_ not in labels:
                p.append(f"'{r.label}' comes from unknown item '{r.from_}'")
            if not re.fullmatch(r"[A-Za-z_]\w*", r.label):
                p.append(f"label {r.label!r} is not a valid variable name")
        for c in self.constraints:
            t = sh.canon(c.term)
            if not (t in g.classes or t in g.attrs or g.is_object(t)):
                p.append(f"unknown constraint term {c.term}")
            if c.op not in OPS:
                p.append(f"unknown operator {c.op}")
            if c.from_ and c.from_ not in labels:
                p.append(f"constraint comes from unknown item '{c.from_}'")
        for gb in self.group_by:
            if gb not in labels:
                p.append(f"group_by {gb} is not a return label")
        for o in self.order_by:
            if o.get("label") not in labels:
                p.append(f"order_by {o.get('label')} is not a return label")
        return p


# ------------------------------------------------------------------------------ query graph
@dataclass
class Tree:
    nodes: dict[str, str]                       # class -> variable
    links: list[tuple]                          # (edge, reverse, from_class, to_class)
    cost: float

    def signature(self) -> tuple:
        return tuple(sorted((e.prop, e.src, e.dst) for e, _, _, _ in self.links))


@dataclass
class Candidate:
    sparql: str
    cost: float
    tree: Tree
    notes: list[str] = field(default_factory=list)


def _var(cls: str, used: set[str]) -> str:
    base = re.sub(r"\W", "", cls.split(":")[-1])
    base = (base[:1].lower() + base[1:]) or "x"
    v, i = base, 2
    while v in used:
        v, i = f"{base}{i}", i + 1
    used.add(v)
    return v


def terminals(plan: Plan, g: SchemaGraph, sh: Shortener) -> list[tuple[str, set[str]]]:
    """(item, acceptable classes) that the tree must contain, besides the focus."""
    out = []
    for item in [*plan.returns, *plan.constraints]:
        if item.from_:
            continue
        t = sh.canon(item.term)
        if t in g.classes:
            out.append((t, {t}))
        else:
            doms = g.domains_of(t)
            if doms:
                out.append((t, doms))
    return out


def search_trees(plan: Plan, g: SchemaGraph, sh: Shortener, k: int = 3) -> list[Tree]:
    """Union of cheapest paths from the focus to every terminal; k alternatives by banning one used edge at a time."""
    focus = sh.canon(plan.focus)

    def one(banned: frozenset) -> Tree | None:
        nodes = {focus: None}
        links, cost = [], 0.0
        for _, accept in terminals(plan, g, sh):
            if any(g.compatible(have, want) for have in nodes for want in accept):
                continue                                    # already in the tree (or a sub/superclass of it)
            best = None
            for start in list(nodes):
                res = g.shortest(start, lambda c: any(g.compatible(c, w) for w in accept), banned)
                if res and (best is None or res[0] < best[0]):
                    best = (res[0], start, res[1])
            if best is None:
                return None
            c0, start, path = best
            cur = start
            for e, rev in path:
                nxt = e.src if rev else e.dst
                # walking into a class already in the tree joins it (one node per class)
                links.append((e, rev, cur, nxt))
                nodes.setdefault(nxt, None)
                cur = nxt
            cost += c0
        return Tree({c: "" for c in nodes}, links, round(cost, 3))

    trees, seen, queue = [], set(), [frozenset()]
    while queue and len(trees) < k:
        banned = queue.pop(0)
        t = one(banned)
        if t is None or t.signature() in seen:
            continue
        seen.add(t.signature())
        trees.append(t)
        for e, rev, _, _ in t.links:                        # alternatives: forbid one edge of this tree
            queue.append(banned | {(e, rev)})
        if len(queue) > 40:
            queue = queue[:40]
    return sorted(trees, key=lambda t: t.cost)


# ------------------------------------------------------------------------------ compiler
NUM = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?")


def _is_term(v: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][\w-]*:[\w.-]+", v)) or v.startswith(("http://", "https://", "urn:"))


def _lit(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    if re.fullmatch(r"[A-Za-z][\w-]*:[\w.-]+", s):
        return s
    if s.startswith(("http://", "https://", "urn:")):
        return f"<{s}>"
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def compile_plan(plan: Plan, g: SchemaGraph, prefixes: dict[str, str], k: int = 3,
                 context: dict | None = None) -> list[Candidate]:
    """Plan -> up to k SPARQL candidates (cheapest query graph first)."""
    sh = Shortener(prefixes)
    probs = plan.validate(g, sh)
    if probs:
        raise PlanError("; ".join(probs))
    context = context or {}
    out = []
    for tree in search_trees(plan, g, sh, k):
        out.append(_emit(plan, g, sh, tree, context))
    if not out:
        raise PlanError("no path in the schema graph connects the plan's terms")
    return out


def _emit(plan: Plan, g: SchemaGraph, sh: Shortener, tree: Tree, ctx: dict) -> Candidate:
    focus = sh.canon(plan.focus)
    notes: list[str] = []

    def node_for(term: str) -> str:
        """The tree node a term hangs on: the class itself, or the property's domain (through subclasses)."""
        doms = {term} if term in g.classes else g.domains_of(term)
        for c in [focus, *tree.nodes]:
            if any(g.compatible(c, d) for d in doms):
                return c
        raise PlanError(f"{term} has no node in the query graph")

    # ---- variable names: a class returned without aggregate is named by its label
    used: set[str] = set()
    var: dict[str, str] = {}
    for r in plan.returns:
        t = sh.canon(r.term)
        if t in g.classes and not r.from_:
            c = node_for(t)
            if c not in var:
                var[c] = r.label if not r.agg else f"{r.label}_v"
                used.add(var[c])
    used |= {r.label for r in plan.returns} | {f"{r.label}_v" for r in plan.returns}
    for c in tree.nodes:
        if c not in var:
            var[c] = _var(c, used)

    # ---- attachments: (node, lines, required, value_var, object_var)
    att: list[dict] = []
    by_label: dict[str, dict] = {}
    for r in plan.returns:
        t = sh.canon(r.term)
        if t in g.classes and not r.from_:
            a = {"node": node_for(t), "lines": [], "required": True, "value": var[node_for(t)], "obj": None,
                 "ret": r}
        else:
            if r.from_:
                src = by_label.get(r.from_)
                if not src or not src["obj"]:
                    raise PlanError(f"'{r.label}' comes from '{r.from_}', which is not concept-valued")
                node, subj = src["node"], src["obj"]
            else:
                node = node_for(t)
                subj = var[node]
            out = r.label if not r.agg else f"{r.label}_v"
            if t in g.attrs or not g.is_object(t):
                lines, obj = [f"?{subj} {t} ?{out} ."], None
            elif r.show == "label":
                obj = f"{r.label}_c"
                lines = [f"?{subj} {t} ?{obj} .", f"?{obj} skos:prefLabel ?{out} ."]
            else:
                obj = out
                lines = [f"?{subj} {t} ?{obj} ."]
            a = {"node": node, "lines": lines, "required": r.required or bool(r.agg), "value": out, "obj": obj,
                 "ret": r, "from": r.from_}
        att.append(a)
        by_label[r.label] = a

    filters, values = [], []
    fresh = 0
    con_var: dict[tuple, str] = {}                          # one variable per (node, property) across constraints
    for c in plan.constraints:
        t = sh.canon(c.term)
        same = None if c.from_ else next((a for a in att if a["ret"] and not a.get("from")
                                          and sh.canon(a["ret"].term) == t), None)
        if t in g.classes:
            node, target = node_for(t), var[node_for(t)]
            att.append({"node": node, "lines": [], "required": True, "value": target, "obj": None, "ret": None})
        elif same is not None:
            same["required"] = True
            target = same["obj"] or same["value"]
        else:
            if c.from_:
                src = by_label.get(c.from_)
                if not src or not src["obj"]:
                    raise PlanError(f"constraint on '{c.from_}', which is not concept-valued")
                node, subj = src["node"], src["obj"]
            else:
                node = node_for(t)
                subj = var[node]
            key = (subj, t)
            if key in con_var:
                target = con_var[key]
            else:
                fresh += 1
                target = con_var[key] = f"k{fresh}"
                att.append({"node": node, "lines": [f"?{subj} {t} ?{target} ."], "required": True, "value": target,
                            "obj": target, "ret": None})
        vals = c.value if isinstance(c.value, list) else [c.value]
        vals = [ctx.get(v[1:], v) if isinstance(v, str) and v.startswith("$") else v for v in vals]
        # one spelling per namespace (ffv:X and ffontov:X are the same concept)
        vals = [sh.canon(v) if isinstance(v, str) and re.fullmatch(r"[A-Za-z][\w-]*:[\w.-]+", v)
                and not v.startswith(("http:", "https:", "urn:")) else v for v in vals]
        if any(isinstance(v, str) and v.startswith("$") for v in vals):
            notes.append(f"slot {c.value} has no value in the context; constraint on {t} dropped")
            continue
        plain = [v for v in vals if isinstance(v, str) and not _is_term(v)]
        if c.op == "in" and plain and len(plain) == len(vals):
            # names and codes: compare the text (a stored literal may carry a language tag or a datatype)
            filters.append(f"FILTER(LCASE(STR(?{target})) IN ({', '.join('LCASE(' + _lit(v) + ')' for v in vals)}))")
        elif c.op == "in":
            values.append(f"VALUES ?{target} {{ {' '.join(_lit(v) for v in vals)} }}")
        elif c.op == "under":
            if len(vals) == 1:
                filters.append(f"?{target} skos:broader* {_lit(vals[0])} .")
            else:
                fresh += 1
                values.append(f"VALUES ?top{fresh} {{ {' '.join(_lit(v) for v in vals)} }}")
                filters.append(f"?{target} skos:broader* ?top{fresh} .")
        elif c.op in ("=", "within") and all(isinstance(v, str) and re.match(r"\d{4}-\d{2}-\d{2}", v) for v in vals):
            # a date compared with "=" would never match a stored date-time: compare the day
            lo, hi = (vals + vals)[:2] if c.op == "within" else (vals[0], vals[0])
            filters.append(f'FILTER(SUBSTR(STR(?{target}), 1, 10) >= "{str(lo)[:10]}" && '
                           f'SUBSTR(STR(?{target}), 1, 10) <= "{str(hi)[:10]}")')
        elif c.op == "within":
            lo, hi = (vals + vals)[:2]
            filters.append(f'FILTER(SUBSTR(STR(?{target}), 1, 10) >= "{str(lo)[:10]}" && '
                           f'SUBSTR(STR(?{target}), 1, 10) <= "{str(hi)[:10]}")')
        elif c.op == "contains":
            filters.append(f"FILTER(CONTAINS(LCASE(STR(?{target})), LCASE({_lit(vals[0])})))")
        elif c.op == "exists":
            pass                                            # the required pattern itself is the test
        elif c.op in ("=", "!=") and isinstance(vals[0], str) and not _is_term(vals[0]) \
                and not NUM.fullmatch(vals[0].strip()):
            filters.append(f"FILTER(LCASE(STR(?{target})) {c.op} LCASE({_lit(vals[0])}))")
        else:
            v0 = vals[0]
            if isinstance(v0, str) and NUM.fullmatch(v0.strip()):      # "0.5" from the model -> 0.5
                v0 = float(v0) if "." in v0 or "e" in v0.lower() else int(v0)
            filters.append(f"FILTER(?{target} {c.op} {_lit(v0)})")

    if ctx.get("record"):
        rec = next((c for c in [focus, *tree.nodes] if g.compatible(c, "ffonto:DataRecord")
                    or g.compatible(c, sh.canon("ffonto:DataRecord"))), None)
        if rec:
            values.insert(0, f"VALUES ?{var[rec]} {{ <{ctx['record']}> }}")
        else:
            notes.append("a record is selected but the query graph has no record node")

    # ---- which links are required: those on the way from the focus to a node with a required attachment
    parent: dict[str, tuple] = {}
    children: dict[str, list[tuple]] = {}
    for link in tree.links:
        e, rev, a, b = link
        if b not in parent and b != focus:
            parent[b] = link
            children.setdefault(a, []).append(link)
    req_nodes = {focus} | {a["node"] for a in att if a["required"]}
    req_links = set()
    for n in req_nodes:
        cur = n
        while cur in parent:
            req_links.add(parent[cur])
            cur = parent[cur][2]

    def link_triple(link) -> str:
        e, rev, a, b = link
        s, o = (var[b], var[a]) if rev else (var[a], var[b])
        return f"?{s} {e.prop} ?{o} ."

    def subtree(n: str) -> list[str]:
        """Patterns of an optional branch below node n: its links, and its attachments as nested OPTIONALs."""
        out = []
        for a in att:
            if a["node"] == n and a["lines"]:
                out.append("OPTIONAL { " + " ".join(a["lines"]) + " }")
        for link in children.get(n, []):
            out.append(link_triple(link))
            out += subtree(link[3])
        return out

    # explicit types where a join alone would let another class in (a SceneDescription also "hasObservation");
    # only nodes of the required part (an optional branch keeps its OPTIONAL semantics)
    typed = {focus} if plan.focus_typed else set()
    auto = set()
    for link in tree.links:
        e, rev, a, b = link
        subj, obj = (b, a) if rev else (a, b)
        for node, side in ((subj, True), (obj, False)):
            if node not in typed and node != CONCEPT and node in req_nodes | {focus} \
                    and (link in req_links) and g.ambiguous_end(e.prop, node, side):
                typed.add(node)
                auto.add(node)
    type_lines = []
    for n in sorted(typed, key=lambda x: (x != focus, x)):
        if not g.instances or n in g.instances:
            type_lines.append(f"?{var[n]} a {n} .")
        else:                                       # the store has no (inferred) instances of n: use its subclasses
            subs = sorted(x for x in g.subclasses(n) if x in g.instances)
            if subs:
                values.append(f"VALUES ?{var[n]}_type {{ {' '.join(subs)} }}")
                type_lines.append(f"?{var[n]} a ?{var[n]}_type .")
            else:
                type_lines.append(f"?{var[n]} a {n} .")
    if auto:
        notes.append("typed to keep other classes out: " + ", ".join(sorted(auto)))
    where = [f"  {v}" for v in values]
    where += [f"  {t}" for t in type_lines]
    order = [focus] + [lk[3] for lk in tree.links]
    done = set()
    for n in order:                                        # required part, in tree order
        if n in done:
            continue
        done.add(n)
        if n in parent and parent[n] in req_links:
            where.append(f"  {link_triple(parent[n])}")
        if n in req_nodes or n == focus:
            for a in att:
                if a["node"] == n and a["required"]:
                    where += [f"  {x}" for x in a["lines"]]
    for n in order:                                        # optional attributes of required nodes
        if n in req_nodes:
            for a in att:
                if a["node"] == n and not a["required"] and a["lines"]:
                    where.append("  OPTIONAL { " + " ".join(a["lines"]) + " }")
    for link in tree.links:                                # optional branches (one block each)
        if link not in req_links and link[2] in req_nodes and parent.get(link[3]) is link:
            where.append("  OPTIONAL { " + " ".join([link_triple(link), *subtree(link[3])]) + " }")
    where += [f"  {f}" for f in filters]

    rets = [a for a in att if a["ret"]]
    aggs = [a for a in rets if a["ret"].agg]
    proj = []
    for a in rets:
        r = a["ret"]
        if r.agg:
            fn = r.agg.upper()
            proj.append(f"({fn}({'DISTINCT ' if fn == 'COUNT' else ''}?{a['value']}) AS ?{r.label})")
            if fn != "COUNT":                     # how many values were aggregated (AVG of nothing is 0)
                proj.append(f"(COUNT(?{a['value']}) AS ?_n_{r.label})")
        else:
            proj.append(f"?{a['value']}")
    head = ("SELECT " if aggs else "SELECT DISTINCT ") + " ".join(proj)
    tail = []
    group = plan.group_by or ([a["ret"].label for a in rets if not a["ret"].agg] if aggs else [])
    if group:
        tail.append("GROUP BY " + " ".join(f"?{by_label[x]['value']}" for x in group))
    if plan.order_by:
        tail.append("ORDER BY " + " ".join(f"{'DESC' if o.get('desc') else 'ASC'}(?{o['label']})"
                                           for o in plan.order_by))
    if plan.limit:
        tail.append(f"LIMIT {int(plan.limit)}")
    q = "\n".join([head, "WHERE {", *where, "}", *tail])
    return Candidate(add_prefixes(q, sh), tree.cost, tree, notes)


def add_prefixes(q: str, sh: Shortener) -> str:
    used = {m.group(1) for m in re.finditer(r"(?<![\w<\"'#?])([A-Za-z][\w-]*):[A-Za-z_]", q)}
    decl = [f"PREFIX {p}: <{sh.px[p]}>" for p in sorted(used) if p in sh.px]
    return "\n".join(decl) + "\n" + q


__all__ = ["Plan", "Ret", "Con", "PlanError", "Candidate", "compile_plan", "search_trees", "CONCEPT"]
