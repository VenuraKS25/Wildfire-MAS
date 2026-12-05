"""PtC linking, version 2: concept linking by meaning and value linking for stored names (no LLM in either).

ConceptIndex  the SKOS concept cards (label + definition) embedded once; a question is cut into short phrases
              (1-3 content words) and every concept is scored by its best cosine similarity to a phrase, so
              "people" finds Person and "which way the slope faces" finds DominantAspect without shared words.
              Merged with the word-match list by reciprocal rank fusion (standard, needs no weights).
ValueIndex    the distinct stored values of name/code attributes (siteName, regionName, eventCode, ...) read once.
              A question is matched against them token by token, rare tokens weighing more (IDF), with a
              fuzzy match for small spelling differences: "Sidi Bel Abbes region" -> `Sidi-Bel Abbes Region`,
              "grid cell (7,3) in Montesinho" -> `Montesinho (grid 7,3)` (the numbers pick the cell),
              "Anuradhapura" -> `query location: Anuradhapura, North Central Province, Sri Lanka`.
              The plan is told the stored spelling, and a name the model still writes differently is replaced
              by the closest stored value of that attribute (snap)."""
from __future__ import annotations

import difflib
import math
import re

STOP = {"the", "a", "an", "of", "in", "on", "at", "for", "to", "and", "or", "is", "are", "was", "were", "be",
        "what", "which", "who", "how", "many", "much", "did", "does", "do", "this", "that", "these", "those",
        "there", "any", "with", "by", "from", "during", "into", "can", "you", "see", "it", "its", "has", "have",
        "had", "me", "show", "tell", "give", "list", "record", "image", "picture", "photo"}
NAME_SUFFIX = ("name", "code")


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def phrases(question: str, n: int = 3) -> list[str]:
    toks = [t for t in tokens(question) if t not in STOP and not t.isdigit()]
    out = []
    for size in range(1, n + 1):
        for i in range(len(toks) - size + 1):
            out.append(" ".join(toks[i:i + size]))
    return list(dict.fromkeys(out))[:40]


def ollama_embedder(base_url: str, model: str = "bge-m3", timeout: int = 120):
    import requests

    base_url = base_url.rstrip("/").removesuffix("/v1")      # models.yaml may give the OpenAI-style .../v1 URL

    def embed(texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), 64):
            r = requests.post(f"{base_url.rstrip('/')}/api/embed", json={"model": model, "input": texts[i:i + 64]},
                              timeout=timeout)
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return out

    return embed


def _unit(vecs):
    import numpy as np

    m = np.asarray(vecs, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def card_words(text: str) -> str:
    """A concept card as plain words for embedding: prefixed names become words (ffontov:AgentKind -> agent kind),
    symbols and quotes go, so the vector carries the meaning and not the notation."""
    t = re.sub(r"\b[A-Za-z][\w-]*:([A-Za-z][\w-]*)", lambda m: re.sub(r"([a-z])([A-Z])", r"\1 \2", m.group(1)), text)
    t = re.sub(r"[\"'⊂<>{}\[\]|]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()[:240]


class ConceptIndex:
    min_sim = 0.65          # chosen on the out-of-catalogue DEV set (link-eval sweep): every found concept >= 0.68
    top = 5                 # every concept found by meaning on the dev set ranked <= 4

    def __init__(self, ids: list[str], matrix, embed):
        self.ids, self.m, self.embed = ids, matrix, embed

    @classmethod
    def build(cls, cat, sh, embed) -> "ConceptIndex":
        cards = [c for c in cat.cards if c.kind == "concept"]
        texts = [card_words(c.text) for c in cards]
        return cls([sh.canon(c.id) for c in cards], _unit(embed(texts)) if texts else None, embed)

    def scores(self, question: str):
        """Best phrase similarity for every concept (numpy array aligned with self.ids), or None."""
        if self.m is None:
            return None
        ph = phrases(question)
        if not ph:
            return None
        return (_unit(self.embed(ph)) @ self.m.T).max(axis=0)

    def search(self, question: str, top: int | None = None, min_sim: float | None = None) -> list[tuple[str, float]]:
        top = self.top if top is None else top
        best = self.scores(question)
        if best is None:
            return []
        ms = self.min_sim if min_sim is None else min_sim
        order = best.argsort()[::-1]
        return [(self.ids[i], float(best[i])) for i in order[:top] if best[i] >= ms]

    def rank_of(self, question: str, concept: str) -> tuple[float, int] | None:
        """(similarity, rank among all concepts) of one concept - for diagnosing what the search missed."""
        best = self.scores(question)
        if best is None or concept not in self.ids:
            return None
        i = self.ids.index(concept)
        return float(best[i]), int((best > best[i]).sum()) + 1


def rrf(*lists: list[str], k: int = 60) -> list[str]:
    """Reciprocal rank fusion of ranked lists (Cormack et al. 2009)."""
    score: dict[str, float] = {}
    for lst in lists:
        for r, x in enumerate(lst):
            score[x] = score.get(x, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda x: -score[x])


class ValueIndex:
    """attribute -> distinct stored values, with token document frequencies for IDF weighting."""

    def __init__(self, values: dict[str, list[str]]):
        self.values = {a: list(dict.fromkeys(v)) for a, v in values.items() if v}
        allv = [v for vs in self.values.values() for v in vs]
        df: dict[str, int] = {}
        for v in allv:
            for t in set(tokens(v)):
                df[t] = df.get(t, 0) + 1
        self.n = max(1, len(allv))
        self.idf = {t: math.log((self.n + 1) / (c + 0.5)) for t, c in df.items()}

    @staticmethod
    def name_attributes(g) -> list[str]:
        return sorted(a for a in g.attrs if a.split(":")[-1].lower().endswith(NAME_SUFFIX))

    @classmethod
    def build(cls, select, g, sh, limit: int = 5000) -> "ValueIndex":
        """select(query) -> rows with ?v. Reads every name/code attribute's distinct values once."""
        vals: dict[str, list[str]] = {}
        for a in cls.name_attributes(g):
            iri = sh.iri(a) if hasattr(sh, "iri") else a
            try:
                rows = select(f"SELECT DISTINCT ?v WHERE {{ ?s <{iri}> ?v . FILTER(isLiteral(?v)) }} LIMIT {limit}")
            except Exception:  # noqa: BLE001
                rows = []
            vs = [str(r.get("v")) for r in rows if r.get("v")]
            if vs:
                vals[a] = vs
        return cls(vals)

    def _match(self, qt: list[str], t: str) -> bool:
        if t in qt:
            return True
        return len(t) >= 5 and any(len(x) >= 5 and difflib.SequenceMatcher(None, x, t).ratio() >= 0.85 for x in qt)

    def score(self, question_tokens: list[str], value: str) -> float:
        vt = list(dict.fromkeys(tokens(value)))
        got = [t for t in vt if self._match(question_tokens, t)]
        if not any(not t.isdigit() for t in got):                      # numbers alone ("0.5") never link a name
            return 0.0
        if all(self.idf.get(t, 0) < 1.0 for t in got if not t.isdigit()) and not any(t.isdigit() for t in got):
            return 0.0                                                 # only common words matched: no link
        hit = sum(self.idf.get(t, 1.0) for t in got)
        miss = sum(self.idf.get(t, 1.0) for t in vt if t not in got)
        nums = [t for t in tokens(value) if t.isdigit()]
        qn = [t for t in question_tokens if t.isdigit()]
        in_order = len(nums) > 1 and any(qn[i:i + len(nums)] == nums for i in range(len(qn)))
        return hit - 0.1 * miss + (2.0 if in_order else 0.0)          # "(7,3)" is cell 7,3, not 3,7

    def search(self, question: str, per_attr: int = 3, rel: float = 0.75) -> list[dict]:
        qt = [t for t in tokens(question) if t not in STOP]
        out = []
        for a, vs in self.values.items():
            scored = sorted(((self.score(qt, v), v) for v in vs), key=lambda x: -x[0])
            scored = [x for x in scored if x[0] > 0]
            if not scored:
                continue
            top = scored[0][0]
            out += [{"attribute": a, "value": v, "score": round(s, 2)}
                    for s, v in scored[:per_attr] if s >= rel * top]
        return sorted(out, key=lambda x: -x["score"])

    def snap(self, attribute: str, written: str, question: str = "") -> str | None:
        """The stored value of `attribute` closest to what the plan wrote (and to the question); None if no match
        or if the written value is already stored."""
        vs = self.values.get(attribute)
        if not vs or any(written.strip().lower() == v.strip().lower() for v in vs):
            return None
        qt = [t for t in tokens(f"{written} {question}") if t not in STOP]
        wt = [t for t in tokens(written) if t not in STOP]
        best = max(((self.score(wt, v) * 2 + self.score(qt, v), v) for v in vs), default=(0, None))
        return best[1] if best[0] > 0 else None
