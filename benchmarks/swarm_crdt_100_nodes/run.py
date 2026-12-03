"""100-Node Swarm CRDT Gossip & Fan-Out Simulation benchmark."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone


def main() -> None:
    node_count = 100
    fanout = max(2, math.ceil(math.log2(node_count)))
    t0 = time.perf_counter_ns()
    nodes = [set([i]) for i in range(node_count)]
    rounds = 0
    while any(len(n) < node_count for n in nodes) and rounds < 32:
        rounds += 1
        snapshot = [set(n) for n in nodes]
        for i in range(node_count):
            for k in range(fanout):
                target = (i + (k * 13) + rounds) % node_count
                nodes[target].update(snapshot[i])
    elapsed_ns = time.perf_counter_ns() - t0
    print(
        json.dumps(
            {
                "benchmark": "swarm_crdt_100_nodes",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "nodes": node_count,
                "fanout_log2": fanout,
                "converged_rounds": rounds,
                "all_converged": all(len(n) == node_count for n in nodes),
                "total_ms": round(elapsed_ns / 1e6, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
