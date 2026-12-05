"""GPU energy of a command:  `wfmas gpu-energy -- wfmas t2s-ablation --configs ptc ...`

Samples `nvidia-smi --query-gpu=power.draw` (all GPUs, watts) every `interval` seconds while the command runs,
integrates the samples over time (trapezoid rule) and writes energy.json into the run folder the command created
(else runs/energy_<time>.json). A short idle baseline is measured first, so the report can give the energy above
idle, which is the part the questions cost. `wfmas t2s-metrics` turns it into Wh per 1,000 questions.

Measure one configuration per run to attribute the energy to it. nvidia-smi reports board power, which covers the
GPU only (not CPU, memory or the rest of the machine)."""
from __future__ import annotations

import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path


def read_power() -> list[float]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10).stdout
    return [float(x) for x in out.split() if x.replace(".", "", 1).isdigit()]


def integrate(samples: list[tuple[float, float]]) -> float:
    """[(t seconds, watts)] -> watt-hours (trapezoid rule)."""
    j = sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(samples, samples[1:]))
    return j / 3600.0


def measure(command: list[str], runs_dir: Path, interval: float = 0.5, idle_seconds: float = 15, log=print) -> int:
    try:
        gpus = len(read_power())
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"nvidia-smi is not available ({e.__class__.__name__}); GPU energy cannot be measured here")
    if not gpus:
        raise SystemExit("nvidia-smi reported no GPU power reading")
    idle_w = 0.0
    if idle_seconds > 0:
        vals = []
        end = time.time() + idle_seconds
        while time.time() < end:
            vals.append(sum(read_power()))
            time.sleep(interval)
        idle_w = sum(vals) / len(vals)
        log(f"idle baseline: {idle_w:.0f} W over {idle_seconds:.0f} s")
    before = {p.name for p in runs_dir.iterdir()} if runs_dir.exists() else set()
    samples: list[tuple[float, float]] = []
    stop = threading.Event()

    def sample():
        t0 = time.time()
        while not stop.is_set():
            try:
                samples.append((time.time() - t0, sum(read_power())))
            except Exception:  # noqa: BLE001 - a missed sample is skipped
                pass
            stop.wait(interval)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    started = time.time()
    rc = subprocess.call(command)
    stop.set()
    th.join(timeout=5)
    secs = time.time() - started
    total = integrate(samples)
    new = sorted((p for p in runs_dir.iterdir() if p.is_dir() and p.name not in before),
                 key=lambda p: p.stat().st_mtime) if runs_dir.exists() else []
    rec = {"command": " ".join(command), "gpus": gpus, "interval_s": interval, "seconds": round(secs, 1),
           "samples": len(samples), "total_wh": round(total, 3), "idle_w": round(idle_w, 1),
           "net_wh": round(max(0.0, total - idle_w * secs / 3600.0), 3),
           "mean_w": round(sum(w for _, w in samples) / len(samples), 1) if samples else None,
           "measured_at": datetime.now().isoformat(timespec="seconds")}
    out = (new[-1] / "energy.json") if new else runs_dir / f"energy_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"GPU energy: {rec['total_wh']:.1f} Wh total, {rec['net_wh']:.1f} Wh above idle, mean {rec['mean_w']} W "
        f"over {secs:.0f} s -> {out}")
    return rc
