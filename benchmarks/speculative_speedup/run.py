"""Speculative Drafting (4-8 steps) & Verification benchmark."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain


def main() -> None:
    steps = 300
    verified = 0
    fast_hits = 0
    with Brain(dim=4, pool_capacity=64) as brain:
        t0 = time.perf_counter_ns()
        for i in range(steps):
            res = brain.step([0.3, -0.2, 0.4, 0.1 * (i % 4)], grounded=True)
            verified += int(res.verified)
            fast_hits += int(res.used_fast_path)
        elapsed_ns = time.perf_counter_ns() - t0
    print(
        json.dumps(
            {
                "benchmark": "speculative_speedup",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "steps": steps,
                "verified_count": verified,
                "fast_path_hits": fast_hits,
                "total_ms": round(elapsed_ns / 1e6, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
