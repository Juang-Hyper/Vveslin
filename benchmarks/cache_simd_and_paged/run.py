"""Cache SIMD & 4KB Paged Surprise-LRU benchmark."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain, TelemetryInspector


def main() -> None:
    entries = 500
    with Brain(dim=4, pool_capacity=64) as brain:
        t0 = time.perf_counter_ns()
        for i in range(entries):
            vec = [0.5 * ((i % 3) + 1), 0.1, -0.2, 0.3]
            brain.step(vec, grounded=True)
        elapsed_ns = time.perf_counter_ns() - t0
        snap = TelemetryInspector(brain).snapshot()
    print(
        json.dumps(
            {
                "benchmark": "cache_simd_and_paged",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "entries": entries,
                "free_slots_after": snap.free_slots,
                "total_ms": round(elapsed_ns / 1e6, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
