"""Schema graph for the Plan-then-Compile (PtC) fallback: how the classes of FFOnto connect.

  nodes   classes (ffonto:ImageRecord, ffonto:SceneEntity, skos:Concept, ...)
  edges   object properties, domain -> range (union domains/ranges give one edge per pair)
  attrs   datatype properties, attached to their domain class
  isa     rdfs:subClassOf, so a node can use the properties of its superclasses

Two sources are merged:
  1. the ontology (rdfs:domain / rdfs:range), and
  2. the data: one summary query of which (subject type, property, object type) triples actually occur. This fills
     the gaps the ontology leaves (sosa:observedProperty and prov:wasAttributedTo have no domain/range in FFOnto)
     and is marked, so search prefers declared edges.

Edge weights make known-good joins cheap:  w = max(floor, 1 - lambda * f(p)),  f(p) = how often the tested CQs
use p (normalised to 0..1), + a small penalty for going against the property direction and for data-only edges.

skos:Concept is a sink: a path may end at a concept but never pass through one (otherwise every two classes with a
concept-valued property would look connected through skos:Concept)."""
from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

CONCEPT = "skos:Concept"
LITERAL = "rdfs:Literal"

SCHEMA_ROWS_QUERIES = {   # no GRAPH clause: GraphDB's default graph is the union of all named graphs
    "classes": """PREFIX owl: <http://www.w3.org/2002/07/owl#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?c ?sup WHERE { ?c a owl:Class . FILTER(isIRI(?c))
  OPTIONAL { ?c rdfs:subClassOf ?sup FILTER(isIRI(?sup)) } }""",
    "properties": """PREFIX owl: <http://www.w3.org/2002/07/owl#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT DISTINCT ?p ?kind ?domain ?range WHERE {
  VALUES ?kind { owl:ObjectProperty owl:DatatypeProperty } ?p a ?kind . FILTER(isIRI(?p))
  OPTIONAL { { ?p rdfs:domain ?domain FILTER(isIRI(?domain)) } UNION
             { ?p rdfs:domain/owl:unionOf/rdf:rest*/rdf:first ?domain } }
  OPTIONAL { { ?p rdfs:range ?range FILTER(isIRI(?range)) } UNION
             { ?p rdfs:range/owl:unionOf/rdf:rest*/rdf:first ?range } } }""",
    # what the data actually contains (object-valued and literal-valued properties)
    "data_objects": """PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT ?st ?p ?ot (COUNT(*) AS ?n) WHERE { ?s ?p ?o . ?s rdf:type ?st . FILTER(isIRI(?o) && ?p != rdf:type)
  OPTIONAL { ?o rdf:type ?ot } } GROUP BY ?st ?p ?ot""",
    "data_literals": """PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT ?st ?p (COUNT(*) AS ?n) WHERE { ?s ?p ?o . ?s rdf:type ?st . FILTER(isLiteral(?o)) } GROUP BY ?st ?p""",
    # which property each concept is actually a value of (ffontov:Firefighter via hasKind, SmokeLayering via
    # sosa:observedProperty, ...): plans may only constrain a property with concepts it really takes
    "concept_usage": """PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?p ?c (COUNT(*) AS ?n) WHERE { ?s ?p ?c . ?c a skos:Concept . FILTER(?p != skos:broader
  && ?p != skos:inScheme && ?p != skos:topConceptOf && ?p != skos:narrower) } GROUP BY ?p ?c""",
}

_PN = re.compile(r"(?<![\w<\"'#])([A-Za-z][\w-]*):([A-Za-z_][\w.-]*[\w-]|[A-Za-z_])")


@dataclass(frozen=True)
class Edge:
    prop: str
    src: str          # domain class
    dst: str          # range class (skos:Concept for concept-valued properties)
    declared: bool    # from the ontology (True) or only seen in the data (False)


@dataclass
class SchemaGraph:
    classes: set[str] = field(default_factory=set)
    supers: dict[str, set[str]] = field(default_factory=dict)       # direct superclasses
    edges: list[Edge] = field(default_factory=list)
    attrs: dict[str, set[str]] = field(default_factory=dict)        # datatype property -> domain classes
    prior: dict[str, float] = field(default_factory=dict)           # property -> 0..1 usage in tested CQs
    instances: set[str] = field(default_factory=set)                # classes with typed instances (incl. inferred)
    concept_use: dict[str, dict[str, int]] = field(default_factory=dict)   # concept -> {property: count}
    lam: float = 0.5
    floor: float = 0.2
    reverse_penalty: float = 0.1
    data_penalty: float = 0.3

    # ---------------------------------------------------------------- building
    @staticmethod
    def from_rows(prefixes: dict[str, str], class_rows: list[dict], prop_rows: list[dict],
                  data_obj_rows: list[dict] | None = None, data_lit_rows: list[dict] | None = None,
                  min_count: int = 1) -> "SchemaGraph":
        sh = Shortener(prefixes)
        g = SchemaGraph()
        g.classes.add(CONCEPT)
        for r in class_rows:
            c = sh(r.get("c"))
            if not c:
                continue
            g.classes.add(c)
            s = sh(r.get("sup"))
            if s and s != c:
                g.supers.setdefault(c, set()).add(s)
                g.classes.add(s)
        props: dict[str, dict] = {}
        for r in prop_rows:
            p = sh(r.get("p"))
            if not p:
                continue
            e = props.setdefault(p, {"kind": "", "dom": set(), "rng": set()})
            e["kind"] = e["kind"] or ("datatype" if "Datatype" in str(r.get("kind")) else "object")
            if sh(r.get("domain")):
                e["dom"].add(sh(r["domain"]))
            if sh(r.get("range")):
                e["rng"].add(sh(r["range"]))
        seen = set()
        for p, e in props.items():
            if e["kind"] == "datatype" or any(x.startswith("xsd:") or x == LITERAL for x in e["rng"]):
                for d in e["dom"] or set():
                    g.attrs.setdefault(p, set()).add(d)
                continue
            for d in e["dom"]:
                for r_ in e["rng"]:
                    key = (p, d, r_)
                    if key not in seen:
                        seen.add(key)
                        g.edges.append(Edge(p, d, r_, True))
                        g.classes.update({d, r_})
        # data-derived edges fill GAPS only: properties the ontology declares no domain/range for. A declared
        # property keeps its declaration (the data summary also lists every inferred supertype of each node, so
        # its rows would add false edges such as prov:Entity -depicts-> ..., inherited by every record).
        g.instances = {sh(r.get("st")) for r in [*(data_obj_rows or []), *(data_lit_rows or [])]} - {None}
        declared_props = {e.prop for e in g.edges} | set(g.attrs)
        cand: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for r in data_obj_rows or []:
            st, p, ot = sh(r.get("st")), sh(r.get("p")), sh(r.get("ot")) or CONCEPT
            if not st or not p or int(float(r.get("n") or 1)) < min_count:
                continue
            if p.startswith(("rdf:", "owl:", "rdfs:")) or p in declared_props:
                continue
            if st in g.classes and ot in g.classes and st != CONCEPT:
                cand[p].add((st, ot))
        for p, pairs in cand.items():
            for st, ot in g._most_specific(pairs):
                g.edges.append(Edge(p, st, ot, False))
        lit: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for r in data_lit_rows or []:
            st, p = sh(r.get("st")), sh(r.get("p"))
            if st in g.classes and p and not p.startswith(("rdf:", "rdfs:", "owl:", "skos:", "dcterms:")) \
                    and p not in declared_props:
                lit[p].add((st, LITERAL))
        for p, pairs in lit.items():
            for st, _ in g._most_specific(pairs):
                g.attrs.setdefault(p, set()).add(st)
        return g

    def _most_specific(self, pairs: set[tuple[str, str]]) -> list[tuple[str, str]]:
        """Drop (subject type, object type) pairs that only exist because a node also carries a supertype:
        keep a pair unless another pair is at least as specific on both sides and strictly more on one."""
        keep = []
        for st, ot in pairs:
            dominated = any((s2, o2) != (st, ot) and self.is_a(s2, st) and (o2 == ot or self.is_a(o2, ot))
                            for s2, o2 in pairs)
            if not dominated:
                keep.append((st, ot))
        return sorted(keep)

    def _covered(self, p: str, st: str, ot: str) -> bool:
        """A data triple is already explained by a declared edge (via subclasses)."""
        return any(e.prop == p and self.is_a(st, e.src) and (self.is_a(ot, e.dst) or e.dst == CONCEPT)
                   for e in self.edges if e.declared)

    def set_priors(self, query_texts: list[str], prefixes: dict[str, str]) -> None:
        """Usage of each property in the tested queries -> 0..1 (path prior)."""
        sh = Shortener(prefixes)
        n: Counter = Counter()
        for q in query_texts:
            for pre, local in _PN.findall(q or ""):
                term = sh.canon(f"{pre}:{local}")
                if term in self.attrs or any(e.prop == term for e in self.edges):
                    n[term] += 1
        top = max(n.values()) if n else 1
        self.prior = {p: c / top for p, c in n.items()}

    # ---------------------------------------------------------------- class hierarchy
    def ancestors(self, c: str) -> set[str]:
        out, todo = {c}, [c]
        while todo:
            for s in self.supers.get(todo.pop(), ()):
                if s not in out:
                    out.add(s)
                    todo.append(s)
        return out

    def is_a(self, c: str, d: str) -> bool:
        return d in self.ancestors(c)

    def compatible(self, have: str, want: str) -> bool:
        return self.is_a(have, want) or self.is_a(want, have)

    # ---------------------------------------------------------------- search
    def weight(self, e: Edge, reverse: bool) -> float:
        w = max(self.floor, 1.0 - self.lam * self.prior.get(e.prop, 0.0))
        return w + (self.reverse_penalty if reverse else 0.0) + (0.0 if e.declared else self.data_penalty)

    def steps(self, c: str):
        """(edge, reverse, next_class) moves from a node of class c (inherits superclass properties)."""
        if c == CONCEPT:
            return
        anc = self.ancestors(c)
        for e in self.edges:
            if e.src in anc:
                yield e, False, e.dst
            if e.dst in anc and e.dst != CONCEPT:
                yield e, True, e.src

    def shortest(self, start: str, goal_ok, banned: frozenset = frozenset()) -> tuple[float, list] | None:
        """Dijkstra from a class to the first class accepted by goal_ok(class); returns (cost, [(edge, reverse)])."""
        best = {start: 0.0}
        heap = [(0.0, 0, start, [])]
        tie = 1
        while heap:
            cost, _, c, path = heapq.heappop(heap)
            if cost > best.get(c, float("inf")):
                continue
            if path and goal_ok(c):
                return cost, path
            for e, rev, nxt in self.steps(c):
                if (e, rev) in banned:
                    continue
                nc = cost + self.weight(e, rev)
                if nc < best.get(nxt, float("inf")):
                    best[nxt] = nc
                    heapq.heappush(heap, (nc, tie, nxt, path + [(e, rev)]))
                    tie += 1
        return None

    def domains_of(self, prop: str) -> set[str]:
        if prop in self.attrs:
            return set(self.attrs[prop])
        return {e.src for e in self.edges if e.prop == prop}

    def subclasses(self, c: str) -> set[str]:
        return {x for x in self.classes if x != c and self.is_a(x, c)}

    def ambiguous_end(self, prop: str, cls: str, subject_side: bool) -> bool:
        """Could this property's subject (or object) be something other than a `cls`? Then a join alone does not
        pin the node's class and it needs an explicit type: ffonto:hasObservation has subjects DataRecord AND
        SceneDescription, so `?record ffonto:hasObservation ?o` also binds ?record to scene descriptions."""
        ends = {e.src if subject_side else e.dst for e in self.edges if e.prop == prop}
        return any(not self.is_a(x, cls) for x in ends if x != CONCEPT)

    def ranges_of(self, prop: str) -> set[str]:
        return {e.dst for e in self.edges if e.prop == prop}

    def is_object(self, prop: str) -> bool:
        return any(e.prop == prop for e in self.edges)

    def to_dict(self) -> dict:
        return {"classes": sorted(self.classes), "supers": {k: sorted(v) for k, v in self.supers.items()},
                "edges": [asdict(e) for e in self.edges], "attrs": {k: sorted(v) for k, v in self.attrs.items()},
                "prior": self.prior, "instances": sorted(self.instances), "concept_use": self.concept_use}

    @staticmethod
    def from_dict(d: dict) -> "SchemaGraph":
        g = SchemaGraph(set(d["classes"]), {k: set(v) for k, v in d["supers"].items()},
                        [Edge(**e) for e in d["edges"]], {k: set(v) for k, v in d["attrs"].items()},
                        dict(d.get("prior") or {}), set(d.get("instances") or []),
                        {k: dict(v) for k, v in (d.get("concept_use") or {}).items()})
        return g

    def set_concept_use(self, rows: list[dict], prefixes: dict[str, str]) -> None:
        sh = Shortener(prefixes)
        for r in rows or []:
            p, c = sh(r.get("p")), sh(r.get("c"))
            if p and c:
                self.concept_use.setdefault(c, {})
                self.concept_use[c][p] = self.concept_use[c].get(p, 0) + int(float(r.get("n") or 1))

    def stats(self) -> dict:
        return {"classes": len(self.classes), "object_edges": len(self.edges),
                "data_only_edges": sum(1 for e in self.edges if not e.declared), "attributes": len(self.attrs),
                "with_prior": len(self.prior)}


class Shortener:
    """Full IRIs -> prefixed names, one spelling per namespace (the first prefix listed for it)."""

    STD = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
           "xsd": "http://www.w3.org/2001/XMLSchema#", "owl": "http://www.w3.org/2002/07/owl#",
           "skos": "http://www.w3.org/2004/02/skos/core#", "sosa": "http://www.w3.org/ns/sosa/",
           "prov": "http://www.w3.org/ns/prov#", "dcterms": "http://purl.org/dc/terms/"}

    def __init__(self, prefixes: dict[str, str]):
        self.px = {**self.STD, **prefixes}
        self.by_ns: dict[str, str] = {}
        for p, ns in self.px.items():
            self.by_ns.setdefault(ns, p)
        self.alias = {p: self.by_ns[ns] for p, ns in self.px.items()}

    def __call__(self, v) -> str | None:
        if not v:
            return None
        s = str(v)
        if s.startswith("_:"):
            return None
        if not s.startswith(("http", "urn")):
            return self.canon(s) if re.fullmatch(r"[A-Za-z][\w-]*:[\w.-]+", s) else None
        for ns in sorted(self.by_ns, key=len, reverse=True):
            if s.startswith(ns) and re.fullmatch(r"[\w.-]+", s[len(ns):] or "-"):
                return f"{self.by_ns[ns]}:{s[len(ns):]}"
        return None

    def canon(self, term: str) -> str:
        p, _, local = term.partition(":")
        return f"{self.alias.get(p, p)}:{local}"

    def iri(self, term: str) -> str:
        p, _, local = term.partition(":")
        return self.px[p] + local if p in self.px else term


def build_from_store(select, prefixes: dict[str, str], query_texts: list[str] | None = None,
                     with_data: bool = True, log=None) -> SchemaGraph:
    """select(query) -> list[dict] (the Toolkit store). Ontology + data summary + priors from tested CQs."""
    rows = {}
    for k, q in SCHEMA_ROWS_QUERIES.items():
        if (k.startswith("data") or k == "concept_usage") and not with_data:
            rows[k] = []
            continue
        try:
            rows[k] = select(q)
        except Exception as e:  # noqa: BLE001 - a failed data summary must not stop the build
            rows[k] = []
            if log:
                log(f"schema graph: {k} query failed ({e.__class__.__name__}: {str(e)[:120]})")
    g = SchemaGraph.from_rows(prefixes, rows["classes"], rows["properties"], rows["data_objects"],
                              rows["data_literals"])
    g.set_concept_use(rows.get("concept_usage") or [], prefixes)
    if query_texts:
        g.set_priors(query_texts, prefixes)
    return g
