"""Live Heartbeat, Exchange Pool & Flight Recorder telemetry inspector."""

from __future__ import annotations

import ctypes

from .abi import TelemetrySnapshot
from .brain import Brain, VveslinError


class TelemetryInspector:
    """Reads out-of-band telemetry and replay digests from a live `Brain`."""

    def __init__(self, brain: Brain) -> None:
        self._brain = brain

    def snapshot(self) -> TelemetrySnapshot:
        """Return a consistent telemetry snapshot from the native runtime."""
        snap = TelemetrySnapshot()
        rc = int(
            self._brain.lib.vveslin_brain_telemetry(
                ctypes.c_void_p(self._brain.handle),
                ctypes.byref(snap),
            )
        )
        if rc != 0:
            raise VveslinError(rc, "vveslin_brain_telemetry failed")
        return snap

    def replay_digest(self) -> int:
        """Return the current deterministic Flight Recorder chain digest."""
        digest = ctypes.c_uint64(0)
        rc = int(
            self._brain.lib.vveslin_brain_replay_digest(
                ctypes.c_void_p(self._brain.handle),
                ctypes.byref(digest),
            )
        )
        if rc != 0:
            raise VveslinError(rc, "vveslin_brain_replay_digest failed")
        return int(digest.value)
