"""ExchangePool zero-copy slot & epoch recycling benchmark."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain


def main() -> None:
    iterations = 1000
    with Brain(dim=4, pool_capacity=64) as brain:
        t0 = time.perf_counter_ns()
        for i in range(iterations):
            brain.step([0.25, -0.15, 0.5, (i % 7) * 0.05], grounded=True)
        elapsed_ns = time.perf_counter_ns() - t0
    print(
        json.dumps(
            {
                "benchmark": "exchange_pool_zero_copy",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "iterations": iterations,
                "total_ms": round(elapsed_ns / 1e6, 3),
                "us_per_tick": round((elapsed_ns / iterations) / 1e3, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
