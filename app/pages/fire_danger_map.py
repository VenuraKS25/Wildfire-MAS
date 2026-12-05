"""Sri Lanka fire map: today's fire danger (FWI) as a coloured grid + NASA FIRMS active fires as a heat map.

Two layers, two sources:
  - Fire danger:  Canadian Fire Weather Index from Open-Meteo weather, computed by the same code the MAS uses
                  (Toolkit.weather_fwi), on a grid of points over the island. This is the *danger* (how easily a
                  fire would start and spread), not fires themselves.
  - Active fires: NASA FIRMS thermal detections for the last 1-7 days (Toolkit.firms_get_hotspots, MAP_KEY from
                  .env), classified by the MAS hotspot filter. Only "likely vegetation fire" detections feed the
                  heat map (weighted by fire radiative power); the other categories are shown as small grey dots.

Nothing is written to the knowledge graph from this page (store=False). Results are cached (FIRMS 15 min,
FWI 3 h) so reloading the page does not repeat the calls. Open it from the sidebar of the main app
(`streamlit run app/streamlit_mas.py`); Streamlit lists every file in app/pages/ automatically."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pydeck as pdk
import streamlit as st

# coarse outline of Sri Lanka (lon, lat), enough to keep grid points on land
SRI_LANKA = [(80.25, 9.83), (80.60, 9.40), (80.95, 8.95), (81.23, 8.57), (81.45, 8.15), (81.70, 7.72),
             (81.88, 7.20), (81.80, 6.75), (81.65, 6.45), (81.12, 6.12), (80.59, 5.92), (80.20, 6.03),
             (79.98, 6.60), (79.85, 6.93), (79.80, 7.60), (79.85, 8.00), (79.90, 8.60), (79.95, 8.95),
             (80.05, 9.30), (80.02, 9.66)]
BBOX = (79.5, 5.8, 82.0, 9.9)           # w, s, e, n
DANGER_COLOURS = {                       # FWI danger classes (same names as the MAS evidence)
    "Low": [46, 139, 87], "Moderate": [154, 205, 50], "High": [255, 200, 0],
    "VeryHigh": [255, 120, 0], "Extreme": [200, 0, 0],
}


def inside(lon: float, lat: float, poly=SRI_LANKA) -> bool:
    """Ray casting point-in-polygon test."""
    hit = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def grid(step: float) -> list[tuple[float, float]]:
    w, s, e, n = BBOX
    pts, lat = [], s + step / 2
    while lat < n:
        lon = w + step / 2
        while lon < e:
            if inside(lon, lat):
                pts.append((round(lon, 3), round(lat, 3)))
            lon += step
        lat += step
    return pts


@st.cache_resource
def toolkit():
    from wildfire_mas.config import get_settings
    from wildfire_mas.tools.toolkit import Toolkit

    return Toolkit(get_settings())


@st.cache_data(ttl=15 * 60, show_spinner="Fetching NASA FIRMS detections …")
def hotspots(days: int) -> dict:
    return toolkit().firms_get_hotspots(area=",".join(map(str, BBOX)), days=days, store=False, max_items=5000)


@st.cache_data(ttl=3 * 3600, show_spinner="Computing fire danger (FWI) over the island …")
def danger_grid(step: float) -> pd.DataFrame:
    tk = toolkit()

    def one(p):
        lon, lat = p
        try:
            r = tk.weather_fwi(lat, lon, store=False)
            t = r["today"]
            return {"lon": lon, "lat": lat, "fwi": round(t["fwi"], 1), "danger": r["danger"], "date": t["date"],
                    "rh": t["rh"], "wind": t["wind"], "temp": t["temp"]}
        except Exception as e:  # noqa: BLE001 - one failed point must not break the map
            return {"lon": lon, "lat": lat, "fwi": None, "danger": None, "error": str(e)[:80]}

    with ThreadPoolExecutor(max_workers=4) as ex:
        return pd.DataFrame(list(ex.map(one, grid(step))))


def cell(lon: float, lat: float, step: float) -> list[list[float]]:
    h = step / 2
    return [[lon - h, lat - h], [lon + h, lat - h], [lon + h, lat + h], [lon - h, lat + h]]


st.set_page_config(page_title="Fire danger map", layout="wide")
st.title("Sri Lanka: fire danger and active fires")

with st.sidebar:
    st.header("Map settings")
    days = st.select_slider("FIRMS detections from the last … days", options=[1, 2, 3, 5, 7], value=2)
    step = st.select_slider("Danger grid spacing (degrees)", options=[0.25, 0.35, 0.5], value=0.5,
                            help="Smaller = finer grid but more weather calls (0.5° ≈ 21 points, 0.35° ≈ 44, 0.25° ≈ 85).")
    show_danger = st.checkbox("Fire danger (FWI) grid", value=True)
    show_heat = st.checkbox("Active-fire heat map (likely wildfires)", value=True)
    show_points = st.checkbox("All detections as points", value=True)
    if st.button("Refresh now"):
        st.cache_data.clear()

try:
    fires = hotspots(days)
except Exception as e:  # noqa: BLE001
    st.error(f"NASA FIRMS request failed: {e}. Check FIRMS_MAP_KEY in .env (`wfmas key-status`).")
    fires = {"hotspots": [], "total": 0, "likely_wildfire": 0, "by_category": {}, "warnings": []}
dg = danger_grid(step) if show_danger else pd.DataFrame()

hs = pd.DataFrame([{"lon": h["longitude"], "lat": h["latitude"], "frp": h.get("frp") or 1.0,
                    "category": (h.get("category") or "unknown").replace("_", " "),
                    "wildfire": bool(h.get("wildfire_evidence")), "time": str(h.get("acq_datetime"))[:16],
                    "confidence": h.get("confidence_raw"), "source": h.get("source")}
                   for h in fires["hotspots"]])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Thermal detections", fires["total"])
c2.metric("Likely vegetation fires", fires["likely_wildfire"])
if not dg.empty and dg["fwi"].notna().any():
    worst = dg.dropna(subset=["fwi"]).sort_values("fwi", ascending=False).iloc[0]
    c3.metric("Highest FWI today", f"{worst['fwi']:.1f}", worst["danger"])
    c4.metric("Grid points High or above",
              int(dg["danger"].isin(["High", "VeryHigh", "Extreme"]).sum()), f"of {int(dg['fwi'].notna().sum())}")

layers = []
if show_danger and not dg.empty:
    d = dg.dropna(subset=["fwi"]).copy()
    d["polygon"] = [cell(lo, la, step) for lo, la in zip(d["lon"], d["lat"])]
    d["colour"] = [DANGER_COLOURS.get(x, [150, 150, 150]) + [110] for x in d["danger"]]
    d["label"] = [f"FWI {f} · {c} · RH {rh:.0f}% · wind {w:.0f} km/h" for f, c, rh, w in
                  zip(d["fwi"], d["danger"], d["rh"], d["wind"])]
    layers.append(pdk.Layer("PolygonLayer", d, get_polygon="polygon", get_fill_color="colour",
                            get_line_color=[255, 255, 255, 60], line_width_min_pixels=0.5, pickable=True))
if show_heat and not hs.empty and hs["wildfire"].any():
    layers.append(pdk.Layer("HeatmapLayer", hs[hs["wildfire"]], get_position=["lon", "lat"], get_weight="frp",
                            radius_pixels=40, intensity=1.2, threshold=0.05, aggregation="SUM"))
if show_points and not hs.empty:
    hs["colour"] = [[220, 30, 30, 230] if w else [90, 90, 90, 160] for w in hs["wildfire"]]
    hs["label"] = [f"{c} · FRP {f:.1f} MW · {t} UTC · conf {k} ({s})" for c, f, t, k, s in
                   zip(hs["category"], hs["frp"], hs["time"], hs["confidence"], hs["source"])]
    layers.append(pdk.Layer("ScatterplotLayer", hs, get_position=["lon", "lat"], get_fill_color="colour",
                            get_radius=900, radius_min_pixels=3, pickable=True))

st.pydeck_chart(pdk.Deck(layers=layers, map_style="light",
                         initial_view_state=pdk.ViewState(latitude=7.85, longitude=80.75, zoom=6.6),
                         tooltip={"text": "{label}"}), use_container_width=True)

st.caption("Colours: " + " · ".join(f"{k}" for k in DANGER_COLOURS) + " (green → red). "
           "Danger = Fire Weather Index from Open-Meteo weather (today, local noon). Heat = NASA FIRMS likely "
           "vegetation fires weighted by fire radiative power; grey dots = detections the filter does not treat as "
           "wildfires (static sources, offshore, persistent, low confidence). FIRMS data are 3–6 hours old.")
if fires.get("warnings"):
    with st.expander("Data warnings"):
        for w in fires["warnings"]:
            st.write("•", w)
if not dg.empty and "error" in dg and dg["error"].notna().any():
    st.warning(f"{int(dg['error'].notna().sum())} grid point(s) had no weather data.")
with st.expander("Tables"):
    if not dg.empty:
        st.dataframe(dg.sort_values("fwi", ascending=False), use_container_width=True)
    if not hs.empty:
        st.dataframe(hs.drop(columns=[c for c in ("colour", "label") if c in hs]), use_container_width=True)
