"""Bounded Chaos & Endurance Soak driver (configurable tick count)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain, TelemetryInspector


def main(ticks: int = 500) -> None:
    with Brain(dim=4, pool_capacity=64) as brain:
        t0 = time.perf_counter_ns()
        for i in range(ticks):
            grounded = (i % 10) != 0
            brain.step([0.2 * ((i % 3) - 1), 0.3, -0.1, 0.4], grounded=grounded)
        elapsed_ns = time.perf_counter_ns() - t0
        snap = TelemetryInspector(brain).snapshot()
    print(
        json.dumps(
            {
                "benchmark": "chaos_and_soak_24h",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ticks": ticks,
                "free_slots": snap.free_slots,
                "total_slots": snap.total_slots,
                "healthy": bool(snap.healthy),
                "total_ms": round(elapsed_ns / 1e6, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
