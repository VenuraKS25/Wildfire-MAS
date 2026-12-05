"""Stage 3: the out-of-catalogue (OOC) test set for Plan-then-Compile (`wfmas ooc-build`, `wfmas ooc-import`).

Every Part A question was written for one of the tested CQs, so it cannot show what the no-CQ path is for.
This builds questions whose answer needs a query that NO tested CQ gives:

  1. candidates from 14 question families (counts, aggregates, filters, date ranges, other paths) instantiated
     on records, sites, months, events and concepts that exist in GraphDB (read-only SELECTs);
  2. a draft gold query for each, written here by hand-made templates - NOT by the PtC compiler, so the gold
     does not share PtC's way of writing queries;
  3. a coverage check against EVERY tested CQ run in the same context (record anchored when the question is):
       in-catalogue   some CQ gives the same values (F1 >= 0.9)          -> dropped
       superset       some CQ's output contains the answer among other values (recall >= 0.9)  -> kept, tagged
       partial        some CQ gives part of the answer (recall >= 0.5)  -> kept, tagged
       uncovered      no CQ gives the answer                              -> kept
     (CQ outputs are expanded with concept labels before the check, so an IRI and its label count as the same);
  4. a review sheet (CSV): keep y/n, edit the question or the gold query, notes.
`wfmas ooc-import` re-runs the kept gold queries (edited or not), re-checks coverage and writes the dataset that
`wfmas t2s-ablation --dataset eval/datasets/ooc.jsonl --split ooc` scores."""
from __future__ import annotations

import csv
import importlib
import json
import random
import re
from datetime import datetime
from pathlib import Path

PX_EXTRA = {"skos": "http://www.w3.org/2004/02/skos/core#", "sosa": "http://www.w3.org/ns/sosa/",
            "xsd": "http://www.w3.org/2001/XMLSchema#", "prov": "http://www.w3.org/ns/prov#"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
FIELDS = ["id", "family", "keep", "question", "question_edited", "record", "date", "coverage", "best_cq",
          "best_cq_recall", "best_cq_F1", "gold_rows", "gold_preview", "gold_sparql", "gold_sparql_edited", "notes"]


def prefix_block(settings) -> str:
    px = {"ffonto": settings.get("ontology.base", "http://purl.org/ffonto#"),
          "ffontov": settings.get("ontology.vocab", "http://purl.org/ffonto/vocab#"), **PX_EXTRA}
    return "\n".join(f"PREFIX {k}: <{v}>" for k, v in px.items()) + "\n"


# ------------------------------------------------------------------------------ GraphDB access (read-only)
def raw_select(config, query: str, timeout: int = 60) -> list[dict]:
    """Rows with full IRIs (for building the candidates)."""
    import requests

    r = requests.post(f"{config.GRAPHDB_URL}/repositories/{config.GRAPHDB_REPO}", data={"query": query},
                      headers={"Accept": "application/sparql-results+json"}, timeout=timeout)
    r.raise_for_status()
    return [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]


def display_select(config, kgm, query: str, timeout: int = 20) -> dict:
    """Rows exactly as t2s-ablation scores them (shortened IRIs, display strings; GraphDB stops slow queries)."""
    import requests

    url = f"{config.GRAPHDB_URL}/repositories/{config.GRAPHDB_REPO}"
    try:
        r = requests.post(url, data={"query": query, "timeout": str(timeout)}, timeout=timeout + 15,
                          headers={"Accept": "application/sparql-results+json"})
    except requests.RequestException as e:
        return {"ok": False, "errors": [f"timeout: no answer from GraphDB in {timeout + 15}s ({e})"], "rows": []}
    if r.status_code >= 300:
        return {"ok": False, "rows": [], "errors": [f"GraphDB error {r.status_code}: {r.text[:300]}"]}
    data = r.json()
    if "boolean" in data:
        return {"ok": True, "rows": [{"answer": str(data["boolean"])}]}
    cols = data["head"]["vars"]
    rows = [{c: (kgm.short(b[c]["value"]) if b[c]["type"] == "uri" else b[c]["value"]) if c in b else ""
             for c in cols} for b in data["results"]["bindings"]]
    return {"ok": True, "rows": rows}


# ------------------------------------------------------------------------------ candidate families
def _month(m: str) -> str:
    y, mm = m.split("-")[:2]
    return f"{MONTHS[int(mm) - 1]} {y}"


# Question families never used while PtC was designed: only for the FINAL test set (--families all/new). They
# combine aggregations, comparison directions and attributes in ways the dev families do not, so their score
# shows whether the design generalises beyond the questions it was tuned on.
NEW_FAMILIES = ("min_attr_month", "days_attr_below", "avg_conf_record", "n_labels_above")
DESIGN_ATTRS = {"fwi", "airTemperatureC"}                      # weather attributes the dev families used


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _words(local: str) -> str:
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", local).replace("_", " ").lower()


def new_family_candidates(sel, pfx: str, rnd: random.Random, per_family: int = 6) -> list[dict]:
    out: list[dict] = []

    def q(body: str) -> list[dict]:
        try:
            return sel(pfx + body)
        except Exception:  # noqa: BLE001
            return []

    def add(fam, question, gold, record=None):
        out.append({"family": fam, "question": question, "record": record, "date": None,
                    "gold_sparql": pfx + gold.strip()})

    attrs = q("""SELECT ?p (COUNT(?v) AS ?n) WHERE { ?w a ffonto:WeatherRecord ; ?p ?v . FILTER(isNumeric(?v)) }
GROUP BY ?p HAVING (COUNT(?v) >= 20)""")
    attrs = [a["p"] for a in attrs if a["p"].split("#")[-1].split("/")[-1] not in DESIGN_ATTRS]
    months = q("""SELECT ?site ?m (COUNT(?w) AS ?n) WHERE { ?w a ffonto:WeatherRecord ;
ffonto:atSite/ffonto:siteName ?site ; ffonto:observationDate ?d . BIND(SUBSTR(STR(?d), 1, 7) AS ?m) }
GROUP BY ?site ?m HAVING (COUNT(?w) >= 5)""")
    rnd.shuffle(months)
    w = ('?w a ffonto:WeatherRecord ; ffonto:atSite/ffonto:siteName ?sn ; ffonto:observationDate ?d . '
         'FILTER(STR(?sn) = "{S}" && SUBSTR(STR(?d), 1, 7) = "{M}")')
    n_min = n_below = 0
    for row in months:
        if not attrs or (n_min >= per_family and n_below >= per_family):
            break
        a = rnd.choice(attrs)
        name = _words(a.split("#")[-1].split("/")[-1])
        S, M = row["site"], row["m"]
        if n_min < per_family:
            add("min_attr_month", f"What was the lowest {name} at {S} in {_month(M)}?",
                f"SELECT (MIN(?v) AS ?minValue) WHERE {{ {w.format(S=S, M=M)} ?w <{a}> ?v }}")
            n_min += 1
        else:
            vals = sorted(v for v in (_num(x.get("v")) for x in
                                      q(f"SELECT ?v WHERE {{ {w.format(S=S, M=M)} ?w <{a}> ?v }}")) if v is not None)
            if len(vals) < 4:
                continue
            th = round(vals[len(vals) // 3], 1)                 # about a third of the days fall below
            add("days_attr_below", f"On which days in {_month(M)} was the {name} below {th:g} at {S}?",
                f"SELECT ?d WHERE {{ {w.format(S=S, M=M)} ?w <{a}> ?v . FILTER(?v < {th}) }} ORDER BY ?d")
            n_below += 1
    preds = q("""SELECT ?r (COUNT(?o) AS ?n) WHERE { ?r ffonto:hasObservation ?o .
?o ffonto:predictedClass ?c ; ffonto:confidence ?x } GROUP BY ?r HAVING (COUNT(?o) >= 3) LIMIT 400""")
    obs = "<{R}> ffonto:hasObservation ?o . ?o ffonto:predictedClass ?c ; ffonto:confidence ?x ."
    rnd.shuffle(preds)
    for i, row in enumerate(preds[: per_family * 2]):
        R = row["r"]
        if i % 2 == 0:
            add("avg_conf_record", "What is the average confidence of the predictions for this record?",
                f"SELECT (AVG(?x) AS ?avgConfidence) WHERE {{ {obs.format(R=R)} }}", R)
        else:
            add("n_labels_above", "How many labels were predicted with a confidence of at least 0.3 for this record?",
                f"SELECT (COUNT(DISTINCT ?c) AS ?n) WHERE {{ {obs.format(R=R)} FILTER(?x >= 0.3) }}", R)
    return out


def candidates(sel, pfx: str, rnd: random.Random, per_family: int = 6) -> list[dict]:
    """sel(query) -> rows with full IRIs. Returns {family, question, record, date, gold_sparql}."""
    out: list[dict] = []

    def q(body: str) -> list[dict]:
        try:
            return sel(pfx + body)
        except Exception:  # noqa: BLE001 - a family whose pattern has no data here is simply skipped
            return []

    def add(fam, question, gold, record=None, date=None):
        out.append({"family": fam, "question": question, "record": record, "date": date,
                    "gold_sparql": pfx + gold.strip()})

    def pick(rows, n):
        rows = list(rows)
        rnd.shuffle(rows)
        return rows[:n]

    # ---- images: the scene description of the selected record
    imgs = q("""SELECT ?r (COUNT(DISTINCT ?e) AS ?n) WHERE { ?sd ffonto:describesRecord ?r ; ffonto:depicts ?e }
GROUP BY ?r HAVING (COUNT(DISTINCT ?e) >= 3) LIMIT 400""")
    sd = "?sd ffonto:describesRecord <{R}> ; ffonto:depicts ?e ."
    fam = {k: 0 for k in ("count_kind", "n_kinds", "kinds_under", "with_state", "property_value")}
    for row in pick(imgs, 60):
        R = row["r"]
        kinds = q(f"""SELECT DISTINCT ?k (SAMPLE(?l) AS ?kl) WHERE {{ {sd.format(R=R)} ?e ffonto:hasKind ?k .
?k skos:prefLabel ?l }} GROUP BY ?k""")
        if kinds and fam["count_kind"] < per_family:
            k = rnd.choice(kinds)
            add("count_kind", f"How many {k['kl']} are in this image?", count_kind_gold(R, k["k"]), R)
            fam["count_kind"] += 1
        if len(kinds) >= 3 and fam["n_kinds"] < per_family:
            add("n_kinds", "How many different kinds of things are depicted in this image?",
                f"SELECT (COUNT(DISTINCT ?k) AS ?n) WHERE {{ {sd.format(R=R)} ?e ffonto:hasKind ?k }}", R)
            fam["n_kinds"] += 1
        if fam["kinds_under"] < per_family:
            parents = q(f"""SELECT ?b (SAMPLE(?l) AS ?bl) (COUNT(DISTINCT ?k) AS ?n) WHERE {{ {sd.format(R=R)}
?e ffonto:hasKind ?k . ?k skos:broader+ ?b . ?b skos:prefLabel ?l }} GROUP BY ?b HAVING (COUNT(DISTINCT ?k) >= 2)""")
            if parents:
                b = rnd.choice(parents)
                add("kinds_under", f"Which kinds of {b['bl']} are depicted in this image?",
                    f"""SELECT DISTINCT ?kind WHERE {{ {sd.format(R=R)} ?e ffonto:hasKind ?k .
  ?k skos:broader* <{b['b']}> ; skos:prefLabel ?kind }}""", R)
                fam["kinds_under"] += 1
        if fam["with_state"] < per_family:
            states = q(f"""SELECT DISTINCT ?s (SAMPLE(?l) AS ?sl) WHERE {{ {sd.format(R=R)} ?e ffonto:hasState ?s .
?s skos:prefLabel ?l }} GROUP BY ?s""")
            if states:
                s = rnd.choice(states)
                add("with_state", f"Which things in this image are in the state '{s['sl']}'?",
                    f"""SELECT DISTINCT ?kind WHERE {{ {sd.format(R=R)} ?e ffonto:hasState <{s['s']}> ;
  ffonto:hasKind/skos:prefLabel ?kind }}""", R)
                fam["with_state"] += 1
        if fam["property_value"] < per_family:
            props = q(f"""SELECT DISTINCT ?p (SAMPLE(?l) AS ?pl) WHERE {{ ?sd ffonto:describesRecord <{R}> ;
ffonto:hasObservation ?o . ?o sosa:observedProperty ?p ; ffonto:hasValueConcept ?v . ?p skos:prefLabel ?l }} GROUP BY ?p""")
            if props:
                p = rnd.choice(props)
                add("property_value", f"What is the {p['pl']} in this image?",
                    f"""SELECT DISTINCT ?value WHERE {{ ?sd ffonto:describesRecord <{R}> ; ffonto:hasObservation ?o .
  ?o sosa:observedProperty <{p['p']}> ; ffonto:hasValueConcept/skos:prefLabel ?value }}""", R)
                fam["property_value"] += 1
        if all(v >= per_family for v in fam.values()):
            break

    # ---- model predictions on a record
    preds = q("""SELECT ?r (COUNT(?o) AS ?n) WHERE { ?r ffonto:hasObservation ?o .
?o ffonto:predictedClass ?c ; ffonto:confidence ?x } GROUP BY ?r HAVING (COUNT(?o) >= 3) LIMIT 400""")
    obs = "<{R}> ffonto:hasObservation ?o . ?o ffonto:predictedClass ?c ; ffonto:confidence ?x ."
    for i, row in enumerate(pick(preds, per_family * 3)):
        R = row["r"]
        f = i % 3
        if f == 0:
            add("max_confidence", "What is the highest confidence of any predicted label for this record?",
                f"SELECT (MAX(?x) AS ?maxConfidence) WHERE {{ {obs.format(R=R)} }}", R)
        elif f == 1:
            add("top_label", "Which label was predicted with the highest confidence for this record?",
                f"SELECT ?label WHERE {{ {obs.format(R=R)} ?c skos:prefLabel ?label }} ORDER BY DESC(?x) LIMIT 1", R)
        else:
            add("labels_above", "Which labels were predicted with a confidence of at least 0.5 for this record?",
                f"SELECT DISTINCT ?label WHERE {{ {obs.format(R=R)} FILTER(?x >= 0.5) ?c skos:prefLabel ?label }}", R)

    # ---- weather: a site and a month (no date slot: the question names them)
    # the month is bound in the pattern and grouped as a variable (GraphDB rejects a projected group expression)
    months = q("""SELECT ?site ?m (COUNT(?w) AS ?n) WHERE { ?w a ffonto:WeatherRecord ;
ffonto:atSite/ffonto:siteName ?site ; ffonto:observationDate ?d ; ffonto:fwi ?f . BIND(SUBSTR(STR(?d), 1, 7) AS ?m) }
GROUP BY ?site ?m HAVING (COUNT(?w) >= 3)""")
    w = ('?w a ffonto:WeatherRecord ; ffonto:atSite/ffonto:siteName ?sn ; ffonto:observationDate ?d . '
         'FILTER(STR(?sn) = "{S}" && SUBSTR(STR(?d), 1, 7) = "{M}")')
    for i, row in enumerate(pick(months, per_family * 3)):
        S, M = row["site"], row["m"]
        f = i % 3
        if f == 0:
            add("max_fwi_month", f"What was the highest FWI at {S} in {_month(M)}?",
                f"SELECT (MAX(?f) AS ?maxFWI) WHERE {{ {w.format(S=S, M=M)} ?w ffonto:fwi ?f }}")
        elif f == 1:
            add("avg_temp_month", f"What was the average air temperature at {S} in {_month(M)}?",
                f"SELECT (AVG(?t) AS ?avgTemp) WHERE {{ {w.format(S=S, M=M)} ?w ffonto:airTemperatureC ?t }}")
        else:
            add("days_fwi_above", f"On which days in {_month(M)} was the FWI above 20 at {S}?",
                f"SELECT ?d WHERE {{ {w.format(S=S, M=M)} ?w ffonto:fwi ?f . FILTER(?f > 20) }} ORDER BY ?d")
    sites = q("""SELECT ?site (COUNT(?w) AS ?n) WHERE { ?w a ffonto:WeatherRecord ; ffonto:atSite/ffonto:siteName ?site ;
ffonto:fireOccurred true } GROUP BY ?site""")
    for row in pick(sites, per_family):
        S = row["site"]
        add("fire_days_site", f"On how many days was a fire recorded at {S}?",
            f"""SELECT (COUNT(DISTINCT ?w) AS ?days) WHERE {{ ?w a ffonto:WeatherRecord ; ffonto:atSite/ffonto:siteName ?sn ;
  ffonto:fireOccurred true . FILTER(STR(?sn) = "{S}") }}""")

    # ---- hazards per event, sound events over audio records
    events = q("""SELECT ?ec (COUNT(DISTINCT ?h) AS ?n) WHERE { ?h a ffonto:Hazard ; ffonto:inEvent/ffonto:eventCode ?ec }
GROUP BY ?ec""")
    for row in pick(events, per_family):
        add("n_hazards_event", f"How many hazards are recorded for event {row['ec']}?",
            f"""SELECT (COUNT(DISTINCT ?h) AS ?n) WHERE {{ ?h a ffonto:Hazard ; ffonto:inEvent/ffonto:eventCode ?ec .
  FILTER(STR(?ec) = "{row['ec']}") }}""")
    sounds = q("""SELECT ?c (SAMPLE(?l) AS ?cl) (COUNT(DISTINCT ?r) AS ?n) WHERE { ?r a ffonto:AudioRecord ;
ffonto:hasObservation ?o . ?o ffonto:predictedClass ?c . ?c skos:prefLabel ?l } GROUP BY ?c""")
    for row in pick(sounds, per_family):
        add("n_audio_with_sound", f"In how many audio recordings was {row['cl']} detected?",
            f"""SELECT (COUNT(DISTINCT ?r) AS ?n) WHERE {{ ?r a ffonto:AudioRecord ; ffonto:hasObservation ?o .
  ?o ffonto:predictedClass <{row['c']}> }}""")
    return out


def count_kind_gold(record: str, kind: str) -> str:
    """How many X are in the image: the individuals, i.e. the sum of ffonto:count over the matching scene entities
    (an entity without a count is one individual) - not the number of entity entries."""
    return ("SELECT (SUM(?c) AS ?n) WHERE { { SELECT DISTINCT ?e (COALESCE(?cnt, 1) AS ?c) WHERE { "
            f"?sd ffonto:describesRecord <{record}> ; ffonto:depicts ?e . ?e ffonto:hasKind/skos:broader* <{kind}> . "
            "OPTIONAL { ?e ffonto:count ?cnt } } } }")


OLD_COUNT = re.compile(r"COUNT\(DISTINCT \?e\) AS \?n\).*?describesRecord <([^>]+)>.*?skos:broader\* <([^>]+)>", re.S)


def regold_count_kind(settings, dataset: Path, log=print) -> Path:
    """Rewrite the count_kind gold of an existing out-of-catalogue file to the individual count (keeps a .bak)."""
    lines = [json.loads(x) for x in dataset.read_text(encoding="utf-8").splitlines() if x.strip()]
    pfx, changed = prefix_block(settings), 0
    for it in lines:
        m = OLD_COUNT.search(it.get("gold_sparql") or "") if it.get("family") == "count_kind" else None
        if m:
            it["gold_sparql"] = pfx + count_kind_gold(m.group(1), m.group(2))
            it["notes"] = (it.get("notes") or "") + " [gold: individuals, sum of ffonto:count]"
            changed += 1
    dataset.with_suffix(dataset.suffix + ".bak").write_text(dataset.read_text(encoding="utf-8"), encoding="utf-8")
    dataset.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    log(f"{changed} count_kind gold queries rewritten in {dataset} (backup: {dataset.name}.bak)")
    return dataset


# ------------------------------------------------------------------------------ coverage against the tested CQs
class Coverage:
    """Runs every tested CQ in the candidate's context once (cached) and compares its values with the gold."""

    def __init__(self, cqs, M, labels: dict[str, str]):
        self.cqs, self.M, self.labels, self.cache = cqs, M, labels, {}

    def cq_cells(self, cq: str, record: str | None) -> tuple[set[str], set[str]]:
        """(values as the metric sees them, the same values with every concept IRI replaced by its label)."""
        cols = getattr(self.cqs.REGISTRY.get(cq), "columns", None) or ()
        key = (cq, record if ("record" in cols or "eventCode" in cols) else None)   # unanchored CQs: run once
        if key not in self.cache:
            try:
                rows = self.cqs.run_cq(cq, record=record)["rows"]
            except Exception:  # noqa: BLE001
                rows = []
            labelled = [{c: self.labels.get(str(v), v) for c, v in r.items()} for r in rows]
            self.cache[key] = (set(self.M._cells(rows)), set(self.M._cells(labelled)))
        return self.cache[key]

    def check(self, gold_rows: list[dict], record: str | None) -> dict:
        g = set(self.M._cells(gold_rows))
        best = {"best_cq": None, "best_cq_recall": 0.0, "best_cq_F1": 0.0}
        if not g:
            return {**best, "coverage": "no values"}

        def prf(c):
            tp = len(g & c)
            rec, prec = (tp / len(g), tp / len(c)) if c else (0.0, 0.0)
            return rec, (2 * prec * rec / (prec + rec) if tp else 0.0)

        for cq in self.cqs.REGISTRY:
            raw, lab = self.cq_cells(cq, record)
            if not raw and not lab:
                continue
            (r1, f1), (r2, f2) = prf(raw), prf(lab)
            rec, f1 = max(r1, r2, prf(raw | lab)[0]), max(f1, f2)   # an IRI and its label are the same value
            if (rec, f1) > (best["best_cq_recall"], best["best_cq_F1"]):
                best = {"best_cq": cq, "best_cq_recall": round(rec, 3), "best_cq_F1": round(f1, 3)}
        cov = ("in-catalogue" if best["best_cq_F1"] >= 0.9 else "superset" if best["best_cq_recall"] >= 0.9
               else "partial" if best["best_cq_recall"] >= 0.5 else "uncovered")
        return {**best, "coverage": cov}


def _bridge(settings):
    from ..kg.ffonto_bridge import FfontoBridge

    br = FfontoBridge(settings)
    if not (br.configured and br.available()):
        raise SystemExit("needs FFONTO_V2_PATH and GraphDB with your ffonto-v2 data")
    return br, br.qa["config"], br.qa["cqs"], br.qa.get("kg"), importlib.import_module("qa.metrics")


def _labels(config, kgm) -> dict[str, str]:
    rows = raw_select(config, "PREFIX skos: <http://www.w3.org/2004/02/skos/core#>\n"
                              "SELECT ?c (SAMPLE(?l) AS ?label) WHERE { ?c skos:prefLabel ?l } GROUP BY ?c", 120)
    return {kgm.short(r["c"]): r["label"] for r in rows if r.get("label")}


def _gold(config, kgm, M, cov: Coverage, item: dict) -> dict:
    res = display_select(config, kgm, item["gold_sparql"], timeout=30)
    rows = res.get("rows") or []
    info = {"gold_ok": res.get("ok"), "gold_rows": len(rows), "gold_error": "; ".join(res.get("errors") or [])[:200],
            "gold_preview": json.dumps(rows[:3], ensure_ascii=False)[:300]}
    if res.get("ok") and rows:
        info.update(cov.check(rows, item.get("record")))
    else:
        info.update(coverage="no values" if res.get("ok") else "gold failed")
    return info


def _key(c: dict) -> str:
    """The same question instance in two sets: same family and same gold query body (prefixes ignored)."""
    body = "\n".join(x for x in (c.get("gold_sparql") or "").splitlines() if not x.startswith("PREFIX"))
    flat = re.sub(r"\s+", " ", body).strip()
    return f"{c.get('family')}|{flat}"


def build(settings, out: Path | None = None, per_family: int = 6, seed: int = 11, log=print,
          families: str = "dev", exclude: Path | None = None) -> Path:
    """families: dev = the 14 design families; new = only the unseen ones; all = both (the final test set).
    exclude: an earlier OOC file (the dev set) - the same question instances are left out."""
    br, config, cqs, kgm, M = _bridge(settings)
    pfx = prefix_block(settings)
    sel = lambda qy: raw_select(config, qy)  # noqa: E731
    rnd = random.Random(seed)
    cands = []
    if families in ("dev", "all"):
        cands += candidates(sel, pfx, rnd, per_family)
    if families in ("new", "all"):
        cands += new_family_candidates(sel, pfx, rnd, per_family)
    if exclude and exclude.exists():
        seen = {_key(json.loads(x)) for x in exclude.read_text(encoding="utf-8").splitlines() if x.strip()}
        before = len(cands)
        cands = [c for c in cands if _key({**c, "gold_sparql": c["gold_sparql"]}) not in seen]
        log(f"{before - len(cands)} candidates already in {exclude.name}: left out")
    log(f"{len(cands)} candidates from {len({c['family'] for c in cands})} families; checking against "
        f"{len(cqs.REGISTRY)} tested CQs ...")
    cov = Coverage(cqs, M, _labels(config, kgm))
    rows, counts = [], {}
    for i, c in enumerate(cands, 1):
        info = _gold(config, kgm, M, cov, c)
        counts[info["coverage"]] = counts.get(info["coverage"], 0) + 1
        if info["coverage"] in ("in-catalogue", "no values", "gold failed"):
            continue
        rows.append({"id": f"{'T' if families != 'dev' else 'OOC'}{len(rows) + 1:03d}", "family": c["family"],
                     "keep": "",
                     "question": c["question"], "question_edited": "", "record": c.get("record") or "",
                     "date": c.get("date") or "", "coverage": info["coverage"], "best_cq": info.get("best_cq") or "",
                     "best_cq_recall": info.get("best_cq_recall"), "best_cq_F1": info.get("best_cq_F1"),
                     "gold_rows": info["gold_rows"], "gold_preview": info["gold_preview"],
                     "gold_sparql": c["gold_sparql"], "gold_sparql_edited": "", "notes": ""})
        if i % 20 == 0:
            log(f"  {i}/{len(cands)}")
    out = out or settings.root / "eval" / "datasets" / f"ooc_candidates_{datetime.now():%Y%m%d_%H%M}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    log(f"coverage of all candidates: {counts}")
    log(f"{len(rows)} candidates for review (in-catalogue / empty ones dropped) -> {out}")
    return out


def import_sheet(settings, sheet: Path, out: Path | None = None, log=print) -> Path:
    br, config, cqs, kgm, M = _bridge(settings)
    cov = Coverage(cqs, M, _labels(config, kgm))
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    kept, problems = [], []
    for r in rows:
        if str(r.get("keep", "")).strip().lower() not in ("y", "yes", "1", "x", "true"):
            continue
        item = {"id": r["id"], "family": r.get("family"), "split": "ooc", "gold_route": "kg", "gold_cq": None,
                "unseen": r.get("family") in NEW_FAMILIES,
                "question": (r.get("question_edited") or r["question"]).strip(),
                "gold_sparql": (r.get("gold_sparql_edited") or r["gold_sparql"]).strip(),
                "record": r.get("record") or None, "date": r.get("date") or None,
                "edited": bool(r.get("question_edited") or r.get("gold_sparql_edited")), "notes": r.get("notes", "")}
        info = _gold(config, kgm, M, cov, item)
        if info["coverage"] in ("gold failed", "no values"):
            problems.append(f"{item['id']}: gold query {info['coverage']} {info.get('gold_error') or ''}")
            continue
        if info["coverage"] == "in-catalogue":
            problems.append(f"{item['id']}: after editing, {info['best_cq']} answers it (F1 {info['best_cq_F1']}): "
                            f"not out-of-catalogue, left out")
            continue
        kept.append({**item, "coverage": info["coverage"], "best_cq": info.get("best_cq"),
                     "best_cq_recall": info.get("best_cq_recall")})
    out = out or settings.root / "eval" / "datasets" / "ooc.jsonl"
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept), encoding="utf-8")
    for p in problems:
        log("  " + p)
    by = {}
    for x in kept:
        by[x["coverage"]] = by.get(x["coverage"], 0) + 1
    log(f"{len(kept)} out-of-catalogue questions ({by}) -> {out}")
    return out
