"""Kernel Forge Register VM gas-metered throughput benchmark."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from vveslin import Brain, TelemetryInspector


def main() -> None:
    ticks = 200
    with Brain(dim=4, pool_capacity=64) as brain:
        goal_id = brain.add_goal("KernelForgeBench", priority=90)
        t0 = time.perf_counter_ns()
        for i in range(ticks):
            brain.step([0.1, 0.2, -0.3, 0.4 + 0.01 * (i % 5)], grounded=True)
        elapsed_ns = time.perf_counter_ns() - t0
        digest = TelemetryInspector(brain).replay_digest()
    print(
        json.dumps(
            {
                "benchmark": "kernel_forge_vm_speed",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "goal_id": goal_id,
                "ticks": ticks,
                "replay_digest": digest,
                "total_ms": round(elapsed_ns / 1e6, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
