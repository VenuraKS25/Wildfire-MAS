"""Trend direction of a short daily series (FWI over the last days), decided by code, not by the LLM.

Least-squares line through the values; the fitted change over the window, relative to the window mean,
decides the direction. Small fitted changes (below `flat_share` of the mean, default 10 %) count as
"about the same", so day-to-day noise is not reported as a trend."""
from __future__ import annotations


def trend(values: list[float], flat_share: float = 0.10) -> dict:
    v = [float(x) for x in values if x is not None]
    n = len(v)
    if n < 3:
        return {"direction": "unknown", "change": None, "share": None, "n": n}
    xm, ym = (n - 1) / 2, sum(v) / n
    sxx = sum((i - xm) ** 2 for i in range(n))
    slope = sum((i - xm) * (y - ym) for i, y in enumerate(v)) / sxx
    change = slope * (n - 1)
    share = change / ym if ym else 0.0
    direction = "about the same" if abs(share) < flat_share else ("rising" if change > 0 else "falling")
    return {"direction": direction, "change": round(change, 1), "share": round(share, 3), "n": n,
            "first": v[0], "last": v[-1], "max": max(v), "min": min(v)}


def sentence(values: list[float], dates: list[str] | None = None, what: str = "FWI") -> str:
    t = trend(values)
    if t["direction"] == "unknown":
        return f"Too few {what} values ({t['n']}) to tell a trend."
    span = f" from {dates[0]} to {dates[-1]}" if dates else ""
    return (f"{what} trend over the last {t['n']} days{span}: {t['direction']} "
            f"(least-squares change {t['change']:+.1f}, {t['share']:+.0%} of the mean; "
            f"values {t['first']:.1f} → {t['last']:.1f}, range {t['min']:.1f}–{t['max']:.1f}). "
            "Changes under 10 % of the mean count as about the same.")
