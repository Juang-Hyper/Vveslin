"""Wait-free Noodle SPSC ring throughput harness."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain, TelemetryInspector


def main() -> None:
    ticks = 1000
    with Brain(dim=8, pool_capacity=128) as brain:
        inspector = TelemetryInspector(brain)
        t0 = time.perf_counter_ns()
        for i in range(ticks):
            brain.step([0.1 * ((i + j) % 5) for j in range(8)], grounded=True)
        elapsed_ns = time.perf_counter_ns() - t0
        snap = inspector.snapshot()
    print(
        json.dumps(
            {
                "benchmark": "noodle_throughput",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ticks": ticks,
                "recorder_len": snap.recorder_len,
                "total_ms": round(elapsed_ns / 1e6, 3),
                "ticks_per_sec": round(ticks / (elapsed_ns / 1e9), 1),
            }
        )
    )


if __name__ == "__main__":
    main()
