"""C-ABI integration tests for `vveslin_ffi` via Python stdlib `ctypes`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vveslin import Brain, TelemetryInspector, VveslinError, __version__, abi_version, load_library


class TestVveslinFFI(unittest.TestCase):
    def test_version_and_abi_handshake(self) -> None:
        self.assertEqual(__version__, "0.0.0")
        lib = load_library()
        self.assertEqual(abi_version(lib), (0, 0, 0))

    def test_brain_step_goal_and_telemetry(self) -> None:
        with Brain(dim=4, pool_capacity=64) as brain:
            inspector = TelemetryInspector(brain)
            goal_id = brain.add_goal("ExplorePlanetaryGrid", priority=80)
            self.assertGreater(goal_id, 0)

            res1 = brain.step([0.5, -0.25, 0.75, 0.1], grounded=True)
            self.assertEqual(res1.tick, 1)
            self.assertEqual(res1.verified, 1)
            self.assertGreater(res1.replay_digest, 0)

            # Ungrounded input must not falsely verify.
            res2 = brain.step([0.1, 0.2, 0.3, 0.4], grounded=False)
            self.assertEqual(res2.tick, 2)
            self.assertEqual(res2.verified, 0)

            snap = inspector.snapshot()
            self.assertEqual(snap.tick, 2)
            self.assertEqual(snap.total_slots, 64)
            self.assertEqual(snap.healthy, 1)
            self.assertEqual(snap.replay_digest, inspector.replay_digest())

    def test_snapshot_roundtrip_and_invalid_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = Path(tmpdir) / "brain_state.vveslin"
            with Brain(dim=4, pool_capacity=64) as brain:
                brain.step([0.3, 0.4, -0.5, 0.2], grounded=True)
                brain.save_snapshot(snap_path)
                self.assertTrue(snap_path.is_file())

                with self.assertRaises(VveslinError):
                    brain.step([float("nan"), 0.0, 0.0, 0.0], grounded=True)

            with Brain(dim=4, pool_capacity=64) as restored:
                restored.load_snapshot(snap_path)
                snap = TelemetryInspector(restored).snapshot()
                self.assertGreaterEqual(snap.tick, 1)


if __name__ == "__main__":
    unittest.main()
