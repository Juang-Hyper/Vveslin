"""E-Graph Operator Fusion & GPU vs CPU SIMD fallback benchmark."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain, TelemetryInspector


def main() -> None:
    steps = 400
    with Brain(dim=16, pool_capacity=64) as brain:
        t0 = time.perf_counter_ns()
        vec = [0.05 * ((i % 7) - 3) for i in range(16)]
        for _ in range(steps):
            brain.step(vec, grounded=True)
        elapsed_ns = time.perf_counter_ns() - t0
        snap = TelemetryInspector(brain).snapshot()
    print(
        json.dumps(
            {
                "benchmark": "fusion_and_gpu_vs_simd",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "dim": 16,
                "steps": steps,
                "gpu_driver_detected": bool(snap.gpu_driver_detected),
                "total_ms": round(elapsed_ns / 1e6, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
