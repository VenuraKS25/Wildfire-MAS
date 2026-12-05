"""NL-to-SPARQL v2 (fix25): execution-guided query selection and slot filling over the tested CQ catalogue.

Why: the free generators (plus, compact) rewrite the graph pattern and break it - with the gold query in the
prompt only 29 of 131 dev queries returned rows (wrong joins ~70, guessed constants ~29, invented terms 27).
v2 never lets the model write a graph pattern. The model makes choices, code builds and runs the query:

  1  Candidates     the planner's CQ + the CQ labels of the nearest dev examples (max 4, de-duplicated)
  2  Execute        each candidate's tested query is run for the question's record / weather day (code);
                    CQ24 / CQ25 / CQ01 (no ?record column) are scoped to the record by provenance (run_scoped)
  3  Evidence card  per candidate: title, two example questions, row count, columns and the values it
                    actually returned (= the real vocabulary for this record; no guessed constants possible)
  4  LLM choice     JSON {"cq": id|null, "filters": {column: [values]}}  (one call, cached by prompt hash)
  5  Validation     cq must be a candidate; filter columns/values must be among the listed ones (case and
                    prefix tolerant); anything else is dropped and counted
  6  Slot filling   mode "slot": rows are kept where column = value; relax-on-empty: if the filter leaves
                    nothing, the unfiltered rows are returned (the answer step decides "no")
  7  Exec guidance  a chosen candidate with 0 rows is replaced by the first candidate that returned rows
  8  Fallback       cq = null or every candidate empty -> the compact free generator (t2s_compact.generate)

Configurations (see fix25_apply.py): v2 (select only), v2-slot (select + filters), v2-noexec (no rows shown, no
switching: ablation of execution guidance), v2-nofallback, v2-locq (the gold CQ is hidden: generalisation).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

CHARS_PER_TOKEN = 3.0
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-", re.I)


def est_tokens(text: str) -> int:
    return math.ceil(len(text or "") / CHARS_PER_TOKEN)


# ------------------------------------------------------------------------------ LLM reply cache
class ReplyCache:
    """Prompt-hash -> reply, persisted as JSON lines. Rounds that only change code replay the replies
    (no GPU time); v2 and v2-slot share one call. Disable with T2S_V2_NO_CACHE=1."""

    def __init__(self):
        self.path: Path | None = None
        self.data: dict[str, dict] = {}
        self.hits = self.misses = 0

    def attach(self, path: Path):
        path = Path(path)
        if self.path == path:
            return
        self.path, self.data = path, {}
        if path.exists():
            for ln in path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(ln)
                    self.data[d["k"]] = d["v"]
                except Exception:  # noqa: BLE001
                    continue

    @staticmethod
    def key(model: str, system: str, user: str) -> str:
        return hashlib.sha1(f"{model}\x00{system}\x00{user}".encode("utf-8")).hexdigest()

    def get(self, k: str):
        if os.environ.get("T2S_V2_NO_CACHE") == "1":
            return None
        v = self.data.get(k)
        self.hits += v is not None
        return v

    def put(self, k: str, v: dict):
        self.misses += 1
        self.data[k] = v
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": v}, default=str) + "\n")


CACHE = ReplyCache()


# ------------------------------------------------------------------------------ 1 candidates
def candidates(planner_cq: str | None, hints: list[str], registry: dict, hide: str | None = None,
               n: int = 4) -> list[str]:
    out = []
    for c in [planner_cq, *(hints or [])]:
        if c and c in registry and c != hide and c not in out:
            out.append(c)
    return out[:n]


# ------------------------------------------------------------------------------ 2 record scoping by provenance
# Three tested CQs have no ?record column: CQ24 / CQ25 (hazards) and CQ01 (records per event). ffonto-v2 narrows
# them by the record's event, and when the record has no event they return the whole graph (first 60 rows).
# v2 scopes them to the record instead; fix24_scoped_gold.py uses this same function for the gold, so gold and v2
# share one definition. The 27 CQ files are not changed (this is a query rewrite at run time).
HAZARD_SCOPE = """VALUES ?record {{ <{rec}> }}
  {{ ?record ffonto:hasObservation ?srcV2 }}
  UNION {{ ?sdV2 ffonto:describesRecord ?record ; ffonto:hasObservation ?srcV2 }}
  UNION {{ ?sdV2 ffonto:describesRecord ?record ; ffonto:depicts ?srcV2 }}
  ?h prov:wasDerivedFrom ?srcV2 ."""
EVENT_SCOPE = "<{rec}> ffonto:aboutEvent ?event ."


def scope_kind(query: str, columns) -> str | None:
    if "record" in (columns or []):
        return None
    if re.search(r"\?h\s+a\s+ffonto:Hazard\b", query or ""):
        return "hazard"
    if re.search(r"ffonto:aboutEvent\s+\?event\b", query or ""):
        return "event"
    return None


def scope_query(query: str, columns, record: str) -> str | None:
    """The CQ query restricted to one record (None if the CQ is record-bound already or not scopable)."""
    kind = scope_kind(query, columns)
    if not kind or not record:
        return None
    block = (HAZARD_SCOPE if kind == "hazard" else EVENT_SCOPE).format(rec=record)
    m = re.search(r"\bWHERE\s*\{", query, re.I)
    if not m:
        return None
    return query[:m.end()] + "\n  " + block + "\n" + query[m.end():]


def select_timeout(kgm, config, query: str, seconds: int = 30) -> tuple[list, list[dict]]:
    """kg.select with a server-side GraphDB timeout (same row format: IRIs shortened by kg.short)."""
    import requests

    url = f"{config.GRAPHDB_URL}/repositories/{config.GRAPHDB_REPO}"
    try:
        r = requests.post(url, data={"query": query, "timeout": seconds}, timeout=seconds + 10,
                          headers={"Accept": "application/sparql-results+json"})
    except requests.RequestException as e:
        raise kgm.KGError(f"GraphDB not reachable or timed out: {e.__class__.__name__}")
    if r.status_code >= 300:
        raise kgm.KGError(f"GraphDB error {r.status_code}: {r.text[:300]}")
    data = r.json()
    cols = data["head"]["vars"]
    rows = [{c: (kgm.short(b[c]["value"]) if b[c]["type"] == "uri" else b[c]["value"]) if c in b else ""
             for c in cols} for b in data["results"]["bindings"]]
    return cols, rows


def run_scoped(cqs, kgm, config, cq_id: str, record: str | None = None, date: str | None = None,
               seconds: int = 30) -> dict:
    """cqs.run_cq, except that CQs without a ?record column are scoped to the record by provenance."""
    cq = cqs.REGISTRY[cq_id]
    sq = scope_query(cq.query, list(cq.columns), record) if record else None
    if sq is None:
        return cqs.run_cq(cq_id, record=record, date=date)
    cols, rows = select_timeout(kgm, config, sq, seconds)
    if date and "date" in cols:
        rows = [r for r in rows if r.get("date", "").startswith(date)]
    return {"cq": cq_id, "title": cq.title, "query": sq, "columns": cols, "rows": rows,
            "filters": {"record (provenance scope)": kgm.short(record)}}


def catalog_without(cat, cq_id: str):
    """A copy of the compact catalog without one query card (leave-one-CQ-out)."""
    from .t2s_compact import Catalog

    return Catalog(cat.prefixes, [c for c in cat.cards if not (c.kind == "query" and c.id == cq_id)],
                   list(cat.extra_terms), dict(cat.aliases))


# ------------------------------------------------------------------------------ 3 evidence cards
def _skip_value(v: str) -> bool:
    s = str(v)
    return not s.strip() or bool(UUID.search(s)) or "/record/" in s or "/data/" in s


def column_values(rows: list[dict], max_cols: int = 10) -> dict[str, list[tuple[str, int]]]:
    """{column: [(value, count), ...]} most frequent first; record IRIs / UUIDs / empty cells skipped."""
    cols: dict[str, Counter] = {}
    for r in rows or []:
        for k, v in r.items():
            if v is None or _skip_value(v):
                continue
            cols.setdefault(k, Counter())[str(v)] += 1
    return dict(list((k, c.most_common()) for k, c in cols.items())[:max_cols])


def _clip(s: str, n: int = 80) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def card_text(cq: str, meta, res: dict | None, max_values: int, show_rows: bool, max_cols: int = 10) -> str:
    title = getattr(meta, "title", None) or (meta.get("title") if isinstance(meta, dict) else "") or ""
    ex = [re.sub(r"^[\s\-–•*]+", "", str(e)) for e in
          list(getattr(meta, "examples", None) or (meta.get("examples", []) if isinstance(meta, dict) else []))[:2]]
    lines = [f"[{cq}] {title}" + (" — e.g. " + "; ".join(f'"{_clip(e, 80)}"' for e in ex) if ex else "")]
    if not show_rows:
        cols = list(getattr(meta, "columns", None) or [])
        if cols:
            lines.append("  columns: " + ", ".join(map(str, cols[:max_cols])))
        return "\n".join(lines)
    if res is None or res.get("error"):
        lines.append(f"  could not run: {_clip((res or {}).get('error') or 'error', 80)}")
        return "\n".join(lines)
    rows = res.get("rows") or []
    if not rows:
        lines.append("  returned 0 rows for this record")
        return "\n".join(lines)
    cv = column_values(rows, max_cols)
    lines.append(f"  returned {len(rows)} row(s) · columns: {', '.join(cv) or '-'}")
    for col, vals in cv.items():
        shown = ", ".join(f"{_clip(v)}" + (f" ({c})" if c > 1 else "") for v, c in vals[:max_values])
        more = f", +{len(vals) - max_values} more" if len(vals) > max_values else ""
        lines.append(f"  {col}: {shown}{more}")
    return "\n".join(lines)


SYSTEM = """You map a question about one stored wildfire record (an image, an audio clip or a weather day) to one tested SPARQL query of the FFOnto knowledge graph, and optionally narrow its result.
{evidence}
Rules:
1. "cq" must be one of the candidate ids. Choose the candidate whose meaning and columns answer the question.{prefer}
2. "filters" is optional: {{"<column>": ["<value>", ...]}} keeps only the rows whose column has one of the values. Copy columns and values exactly as listed. Use a filter only when the question names one specific thing (a kind, a class, a sign, a sensor). Never filter numbers or dates. Use {{}} when the question asks about everything ("what is visible", "list", "describe").
3. Reply "cq": null only if no candidate is about the question's topic at all. A yes/no question ("Is X visible / recorded / present?") is answered by the candidate whose topic covers X even when X is not among its values: the answer may then be "no", which is decided later from the rows.
Reply JSON only: {{"cq": "<id or null>", "filters": {{}}, "reason": "<at most 15 words>"}}"""
EVIDENCE_ON = "Every candidate below was already executed for this record: you see how many rows it returned, its columns and the values it returned."
EVIDENCE_OFF = "The candidates below are described by their title, example questions and columns."
PREFER_ON = " A candidate that returned 0 rows cannot answer it."


def build_prompt(question: str, cands: list[str], registry: dict, results: dict, show_rows: bool,
                 context_window: int, budget_share: float) -> tuple[str, str, dict]:
    system = SYSTEM.format(evidence=EVIDENCE_ON if show_rows else EVIDENCE_OFF, prefer=PREFER_ON if show_rows else "")
    budget = int(context_window * budget_share)
    for max_values, max_cols in ((8, 10), (5, 8), (3, 6), (2, 5), (1, 4)):
        cards = [card_text(c, registry.get(c), results.get(c), max_values, show_rows, max_cols) for c in cands]
        user = f"Question: {question}\n\nCandidates:\n" + "\n".join(cards)
        tok = est_tokens(system) + est_tokens(user)
        if tok <= budget:
            break
    return system, user, {"est_tokens": tok, "budget_tokens": budget, "share_of_window": round(tok / context_window, 3),
                          "max_values": max_values}


# ------------------------------------------------------------------------------ 5 validation
def _norm(v: str) -> str:
    s = str(v).strip().strip('"').lower()
    s = re.split(r"[#/]", s)[-1]
    if re.match(r"^[a-z][\w-]*:", s):
        s = s.split(":", 1)[1]
    return re.sub(r"[\s_-]+", "", s)


def validate(reply: dict, cands: list[str], results: dict) -> tuple[str | None, dict[str, list[str]], list[str]]:
    """Returns (cq or None, filters with exact row values, problems)."""
    problems = []
    cq = reply.get("cq")
    cq = None if cq in (None, "", "null", "None") else str(cq).strip().upper().replace(" ", "")
    if cq and cq not in cands:
        problems.append(f"cq {cq!r} is not a candidate")
        cq = None
    filters: dict[str, list[str]] = {}
    raw = reply.get("filters") or {}
    if cq and isinstance(raw, dict) and raw:
        rows = (results.get(cq) or {}).get("rows") or []
        cv = column_values(rows, max_cols=999)
        lower_cols = {c.lower(): c for c in cv}
        for col, vals in raw.items():
            c = lower_cols.get(str(col).strip().lstrip("?").lower())
            if c is None:
                problems.append(f"filter column {col!r} not in {cq}")
                continue
            if not isinstance(vals, list):
                vals = [vals]
            exact = {_norm(v): v for v, _ in cv[c]}
            keep = []
            for v in vals:
                m = exact.get(_norm(v))
                if m is None:
                    problems.append(f"filter value {v!r} not returned for column {c}")
                elif m not in keep:
                    keep.append(m)
            if keep:
                filters[c] = keep
    return cq, filters, problems


def apply_filters(rows: list[dict], filters: dict[str, list[str]]) -> list[dict]:
    if not filters:
        return rows
    return [r for r in rows if all(str(r.get(c)) in set(vs) for c, vs in filters.items())]


# ------------------------------------------------------------------------------ the generator
async def generate(question: str, cands: list[str], run_cq, chat_json, registry: dict, mode: str = "slot",
                   exec_guided: bool = True, fallback=None, context_window: int = 8192, budget_share: float = 0.35,
                   model_tag: str = "", cache: ReplyCache | None = CACHE, null_policy: str = "candidate") -> dict:
    """run_cq(cq_id) -> {"query", "rows"} (raises on failure); chat_json(system, user) -> dict (async);
    fallback(hints) -> awaitable compact result dict, or None.
    Returns {ok, sparql, rows, cq_used, mode_used, filters, relaxed, problems, prompt_stats, llm_calls}."""
    results: dict[str, dict] = {}
    for c in cands:                                   # 2 execute every candidate for this record (code)
        try:
            res = run_cq(c)
            results[c] = {"query": res.get("query"), "rows": res.get("rows") or [], "error": None}
        except Exception as e:  # noqa: BLE001
            results[c] = {"query": None, "rows": [], "error": f"{e.__class__.__name__}: {str(e)[:120]}"}
    nonempty = [c for c in cands if results[c]["rows"]]
    system, user, stats = build_prompt(question, cands, registry, results, exec_guided, context_window, budget_share)
    calls = 0
    reply: dict = {}
    if cands:
        k = ReplyCache.key(model_tag, system, user)
        cached = cache.get(k) if cache else None
        if cached is not None:
            reply = cached
            stats["cache"] = "hit"
        else:
            try:
                out = await chat_json(system, user)
                reply = out if isinstance(out, dict) else json.loads(out)
            except Exception as e:  # noqa: BLE001
                reply = {}
                stats["llm_error"] = e.__class__.__name__
            calls = 1
            if cache and reply:
                cache.put(k, reply)
    cq, filters, problems = validate(reply, cands, results)
    how = "v2:llm"
    if cq is None or (exec_guided and not results[cq]["rows"]):     # 7/8 exec guidance and fallback
        # null_policy "candidate": a tested query with evidence beats free generation; the compact fallback only
        # runs when no candidate returned rows. "fallback" (v2-locq): the model said no CQ fits, so free generation
        # gets the first try - that is what leave-one-CQ-out is meant to test.
        try_fb = fallback is not None and (not nonempty or (cq is None and null_policy == "fallback")
                                           or not exec_guided)
        if try_fb:
            fb = await fallback(cands)
            calls += len(fb.get("attempts") or [])
            if fb.get("rows"):
                return {"ok": True, "sparql": fb.get("sparql"), "rows": fb.get("rows") or [], "cq_used": None,
                        "mode_used": "v2:fallback-compact", "filters": {}, "relaxed": False,
                        "problems": problems + list(fb.get("problems") or []), "prompt_stats": stats,
                        "llm_calls": calls, "reply": reply}
            how = "v2:fallback-empty"
        if exec_guided and nonempty:
            how = ("v2:switched" if cq else "v2:null->candidate") if how == "v2:llm" else how + "->candidate"
            cq, filters = nonempty[0], {}
        elif cq is None:
            cq = cands[0] if cands else None
            how = "v2:null->first" if how == "v2:llm" else how + "->first"
    if cq is None:
        return {"ok": False, "sparql": None, "rows": [], "cq_used": None, "mode_used": "v2:no-candidate",
                "filters": {}, "relaxed": False, "problems": problems or ["no candidate CQ"], "prompt_stats": stats,
                "llm_calls": calls, "reply": reply}
    rows = results[cq]["rows"]
    relaxed = False
    if mode == "slot" and filters:                   # 6 slot filling with relax-on-empty
        kept = apply_filters(rows, filters)
        if kept:
            rows = kept
        else:
            relaxed = True
    applied = filters if (mode == "slot" and not relaxed) else {}
    q = results[cq]["query"]
    if q and applied:
        q = q.rstrip() + "\n# v2 slot filter, applied to the rows by code: " + json.dumps(applied)
    return {"ok": results[cq]["error"] is None, "sparql": q, "rows": rows, "cq_used": cq, "mode_used": how,
            "filters": applied, "relaxed": relaxed, "problems": problems, "prompt_stats": stats, "llm_calls": calls,
            "reply": reply}
