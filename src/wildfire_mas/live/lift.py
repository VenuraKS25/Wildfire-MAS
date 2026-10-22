"""Lift live data (FIRMS hotspots, weather, FWI) into FFOnto RDF.

Layers follow FFOnto, reusing its classes and properties:
  DATA   ffonto:SatelliteHotspot
         ffonto:LiveWeatherRecord (a ffonto:WeatherRecord: atSite, observationDate, airTemperatureC,
         relativeHumidityPct, windSpeedKmh, rainMm, ffmc, dmc, dc, isi, bui, fwi, previousRecord)
  CLAIMS ffonto:HotspotClassification (a ffonto:ModelObservation; ffonto:confidence as xsd:double)
  PROV   prov:Activity per fetch (endpoint stored with the MAP_KEY redacted)
Numbers that FFOnto types as xsd:double are written as xsd:double (mixing decimal and
double on one property would make the ontology inconsistent under its range axioms).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from ..config import Settings
from ..kg.turtle import Lit, TurtleDoc
from .firms import FirmsResult, Hotspot
from .geo import wkt_point
from .weather import FWIReport, WeatherNow

GEO_WKT = "http://www.opengis.net/ont/geosparql#wktLiteral"

CATEGORY_CONCEPT = {
    "likely_vegetation_fire": "ffontov:LikelyVegetationFire",
    "low_confidence": "ffontov:LowConfidenceDetection",
    "persistent_static_source": "ffontov:PersistentStaticHeatSource",
    "static_land_source": "ffontov:StaticLandHeatSource",
    "volcanic": "ffontov:VolcanicHeatSource",
    "offshore": "ffontov:OffshoreHeatSource",
}


XSD_DOUBLE = "http://www.w3.org/2001/XMLSchema#double"
XSD_DATETIME = "http://www.w3.org/2001/XMLSchema#dateTime"


def _dbl(v):
    """xsd:double literal (FFOnto's range for measurements and confidences)."""
    return None if v is None else Lit(repr(float(v)), XSD_DOUBLE)


def _fl(v):
    return None if v is None else float(v)


def _h(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


class LiveLifter:
    def __init__(self, settings: Settings):
        self.s = settings
        self.data = settings.ns["data"]

    def doc(self) -> TurtleDoc:
        return TurtleDoc({"ffo": self.s.ns["ffo"], "ffv": self.s.ns["ffv"], "data": self.data})

    def _geom(self, d: TurtleDoc, subj: str, lat: float, lon: float) -> None:
        g = subj + "/geom" if subj.startswith("http") else subj + "_geom"
        d.add_iri(subj, "geo:hasGeometry", g)
        d.add_iri(g, "a", "geo:Geometry")
        d.add(g, "geo:asWKT", Lit(wkt_point(lat, lon), GEO_WKT))
        d.add(subj, "ffonto:latitude", round(lat, 6))
        d.add(subj, "ffonto:longitude", round(lon, 6))

    def fetch_activity(self, d: TurtleDoc, kind: str, endpoint: str, product: str | None = None) -> str:
        now = datetime.now(timezone.utc)
        act = f"{self.data}fetch/{_h(kind, endpoint, now.isoformat())}"
        d.add_iri(act, "a", "prov:Activity")
        d.add(act, "prov:startedAtTime", now)
        d.add(act, "ffonto:sourceEndpoint", endpoint)
        d.add(act, "ffonto:sourceKind", kind)
        if product:
            d.add(act, "ffonto:sourceProduct", product)
        return act

    def hotspots(self, res: FirmsResult, d: TurtleDoc | None = None) -> TurtleDoc:
        d = d or self.doc()
        act = self.fetch_activity(d, "NASA FIRMS", "; ".join(res.urls_redacted), ",".join(res.sources))
        for h in res.hotspots:
            self.hotspot(d, h, act)
        return d

    def hotspot(self, d: TurtleDoc, h: Hotspot, activity: str) -> str:
        s = f"{self.data}hotspot/{h.key}"
        d.add_iri(s, "a", "ffonto:SatelliteHotspot")
        d.add(s, "ffonto:acquiredAt", h.acq_datetime)
        self._geom(d, s, h.latitude, h.longitude)
        d.add(s, "ffonto:fromProduct", h.source)
        d.add(s, "ffonto:satellite", h.satellite)
        d.add(s, "ffonto:instrument", h.instrument)
        d.add(s, "ffonto:frpMW", _dbl(h.frp))
        d.add(s, "ffonto:brightnessK", _dbl(h.brightness))
        d.add(s, "ffonto:brightness2K", _dbl(h.brightness_2))
        d.add(s, "ffonto:dayNight", h.daynight)
        d.add(s, "ffonto:firmsConfidence", h.confidence_raw)
        if h.fire_type is not None:
            d.add(s, "ffonto:firmsType", h.fire_type)
        d.add_iri(s, "prov:wasGeneratedBy", activity)
        # CLAIMS layer: the detection as a model claim with confidence + our classification
        c = f"{self.data}claim/hotspot/{h.key}"
        d.add_iri(c, "a", "ffonto:HotspotClassification")
        d.add_iri(c, "ffonto:aboutHotspot", s)
        d.add(c, "ffonto:confidence", _dbl(round(h.confidence_score, 3)))
        if h.category:
            d.add_iri(c, "ffonto:detectionCategory", CATEGORY_CONCEPT[h.category])
            d.add(c, "ffonto:isWildfireEvidence", bool(h.wildfire_evidence))
            d.add_all(c, "ffonto:classificationReason", h.reasons)
        d.add_iri(c, "prov:wasGeneratedBy", activity)
        if h.enrichment:
            self._enrichment(d, s, c, h.enrichment)
        return s

    def _enrichment(self, d: TurtleDoc, s: str, c: str, e: dict) -> None:
        """Where the hotspot is (hotspot node) and what the fire likely is (classification node)."""
        from .enrich import slug

        d.add(s, "ffonto:locationUncertaintyM", _dbl(e.get("uncertainty_m")))
        for key, cls in (("protected_area", "ffonto:ProtectedArea"), ("forest", "ffonto:ForestArea")):
            a = e.get(key)
            if a:
                iri = f"{self.data}{key.replace('_', '')}/{slug(a['name'])}"
                d.add_iri(iri, "a", cls)
                d.add(iri, "rdfs:label", a["name"])
                d.add(iri, "ffonto:designation", a.get("designation"))
                d.add_iri(s, "ffonto:withinProtectedArea" if key == "protected_area" else "ffonto:withinForest", iri)
        adm = e.get("admin") or {}
        d.add(s, "ffonto:inProvince", adm.get("province"))
        d.add(s, "ffonto:inDistrict", adm.get("district"))
        d.add(s, "ffonto:inDivision", adm.get("division"))
        pl = e.get("place")
        if pl:
            d.add(s, "ffonto:nearestPlace", pl["name"])
            d.add(s, "ffonto:nearestPlaceKm", _dbl(pl["km"]))
            d.add(s, "ffonto:locationDescription", pl["text"])
        lc = e.get("land_cover")
        if lc:
            d.add_iri(s, "ffonto:landCoverClass", f"ffontov:LandCover_{lc['dominant']}")
            d.add(s, "ffonto:wildlandShare", _dbl(lc["wildland_share"]))
        if e.get("elevation_m") is not None:
            d.add(s, "ffonto:elevationM", _dbl(e["elevation_m"]))
        if e.get("context"):
            d.add_iri(c, "ffonto:fireContext", f"ffontov:FireContext_{e['context']}")
            d.add_all(c, "ffonto:fireContextReason", e.get("context_reasons", []))

    def _weather_record(self, d: TurtleDoc, s: str, site: str | None, date_iso: str, act: str) -> None:
        d.add_iri(s, "a", "ffonto:LiveWeatherRecord")
        d.add_iri(s, "a", "ffonto:WeatherRecord")   # explicit, so CQ08/CQ09 match without inference
        d.add_iri(s, "ffonto:atSite", site)
        d.add(s, "ffonto:observationDate", Lit(f"{date_iso[:10]}T00:00:00Z", XSD_DATETIME))
        d.add_iri(s, "prov:wasGeneratedBy", act)

    def weather(self, w: WeatherNow, site: str | None = None, d: TurtleDoc | None = None) -> TurtleDoc:
        d = d or self.doc()
        act = self.fetch_activity(d, "Open-Meteo current", "https://api.open-meteo.com/v1/forecast")
        s = f"{self.data}liveweather/now/{_h(w.lat, w.lon, w.time_local)}"
        self._weather_record(d, s, site, w.time_local or datetime.now(timezone.utc).isoformat(), act)
        d.add(s, "ffonto:observedAtLocal", w.time_local)
        d.add(s, "ffonto:airTemperatureC", _dbl(w.temp_c))
        d.add(s, "ffonto:relativeHumidityPct", _dbl(w.rh_pct))
        d.add(s, "ffonto:windSpeedKmh", _dbl(w.wind_kmh))
        d.add(s, "ffonto:rainMm", _dbl(w.precip_mm))
        return d

    def fwi(self, r: FWIReport, site: str | None = None, d: TurtleDoc | None = None) -> TurtleDoc:
        """One ffonto:WeatherRecord per day (noon weather + FWI codes), chained with previousRecord."""
        from .fwi import danger_class

        d = d or self.doc()
        act = self.fetch_activity(d, "FWI computation", r.source)
        classes = self.s.get("danger.fwi_classes")
        prev = None
        for day in r.trend:
            s = self.fwi_day_iri(r.lat, r.lon, day.date)
            self._weather_record(d, s, site, day.date, act)
            d.add(s, "ffonto:airTemperatureC", _dbl(day.temp))
            d.add(s, "ffonto:relativeHumidityPct", _dbl(day.rh))
            d.add(s, "ffonto:windSpeedKmh", _dbl(day.wind))
            d.add(s, "ffonto:rainMm", _dbl(day.rain))
            for k in ("ffmc", "dmc", "dc", "isi", "bui", "fwi"):
                d.add(s, f"ffonto:{k}", _dbl(getattr(day, k)))
            d.add_iri(s, "ffonto:dangerClass", f"ffontov:FWIDanger{danger_class(day.fwi, classes)}")
            d.add_iri(s, "ffonto:previousRecord", prev)
            prev = s
        return d

    def fwi_day_iri(self, lat: float, lon: float, date: str) -> str:
        return f"{self.data}liveweather/fwi/{_h(round(lat, 4), round(lon, 4), date)}"
