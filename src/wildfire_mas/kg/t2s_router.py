"""The NL-to-SPARQL routing evaluated as `hybrid2-trust` (t2s-ablation), shared by the evaluation and the KG agent.

  planner's CQ fits     run it; an empty result is TRUSTED ("nothing in the knowledge graph", no cascade)
                        but a question asking for a computed answer (count, average, extreme, threshold) that gets
                        a multi-row listing is tried with PtC; PtC's rows replace the listing if it answers
  no CQ fits            Plan-then-Compile with linking version 2 (concepts by meaning, stored names)

Settings (config/settings.yaml, all optional):
  t2s.pipeline          hybrid2-trust (default) | legacy  (legacy = the KG agent before this change: t2s.engine,
                        PtC exemplars, word-only linking, no shape check)
  ptc.embed_model       embedding model for concept linking (default bge-m3, served by Ollama)
  ptc.concept_min_sim   0.65 (chosen on the out-of-catalogue dev set)
  ptc.shape_check       true
"""
from __future__ import annotations

import re

# a question that asks for a computed answer (a CQ listing does not compute it)
AGG_CUE = re.compile(
    r"\b(how many|number of|how much|average|mean|total|sum of|highest|lowest|maximum|minimum|peak|top|"
    r"most likely|most common|at least|at most|more than|less than|fewer than|greater than|above|below)\b", re.I)

PIPELINES = ("hybrid2-trust", "legacy", "template")


def pipeline(settings) -> str:
    p = str(settings.get("t2s.pipeline", "hybrid2-trust") or "hybrid2-trust")
    if p not in PIPELINES:
        raise ValueError(f"t2s.pipeline must be one of {', '.join(PIPELINES)}, not {p!r}")
    return p


def wrong_shape(question: str, rows: list | None) -> bool:
    """A count / average / extreme / threshold question answered by a listing of several rows."""
    return bool(rows) and len(rows) > 1 and bool(AGG_CUE.search(question or ""))


def has_values(rows: list | None) -> bool:
    """Rows that carry at least one non-empty cell (an all-empty aggregate row is no answer)."""
    for r in rows or []:
        for k, v in (r.items() if isinstance(r, dict) else []):
            if not str(k).startswith("_n_") and v not in (None, "", []):
                return True
    return False


_CONCEPT_CACHE: dict[tuple, object] = {}


def concept_index(cat, prefixes: dict, base_url: str, model: str, min_sim: float, log=None):
    """ConceptIndex over the catalog's concept cards, embedded once per process (cached on the concept ids),
    or None when the embedding model cannot be reached (PtC then links concepts by words only)."""
    from .linking import ConceptIndex, ollama_embedder
    from .schema_graph import Shortener

    ids = tuple(sorted(c.id for c in cat.cards if c.kind == "concept"))
    key = (base_url, model, ids)
    if key not in _CONCEPT_CACHE:
        try:
            _CONCEPT_CACHE[key] = ConceptIndex.build(cat, Shortener(prefixes), ollama_embedder(base_url, model))
        except Exception as e:  # noqa: BLE001 - linking by meaning is an addition, not a requirement
            if log:
                log(f"concept linking by meaning unavailable ({model}: {e.__class__.__name__}); words only")
            _CONCEPT_CACHE[key] = None
    idx = _CONCEPT_CACHE[key]
    if idx is not None:
        idx.min_sim = float(min_sim)
    return idx
