"""Master runner executing all 8 Vveslin benchmark suites."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SUITES = [
    "exchange_pool_zero_copy",
    "noodle_throughput",
    "cache_simd_and_paged",
    "fusion_and_gpu_vs_simd",
    "speculative_speedup",
    "swarm_crdt_100_nodes",
    "kernel_forge_vm_speed",
    "chaos_and_soak_24h",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    for suite in SUITES:
        script = root / suite / "run.py"
        if not script.is_file():
            continue
        spec = importlib.util.spec_from_file_location(f"bench_{suite}", script)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.main()


if __name__ == "__main__":
    main()
