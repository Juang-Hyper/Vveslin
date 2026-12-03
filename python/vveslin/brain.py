"""High-level Brain, C3 goal, and snapshot controls over `vveslin_ffi`."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence

from .abi import StepResult, load_library


class VveslinError(RuntimeError):
    """Raised when a native `vveslin_ffi` call returns a non-zero error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"{message} (code={code})")
        self.code = code


class Brain:
    """Safe RAII wrapper around an opaque `VveslinBrainHandle`."""

    def __init__(
        self,
        dim: int = 4,
        pool_capacity: int = 64,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if pool_capacity <= 0 or pool_capacity % 64 != 0:
            raise ValueError("pool_capacity must be a positive multiple of 64")
        self._lib = load_library(lib_path)
        self._dim = dim
        handle = self._lib.vveslin_brain_create(
            ctypes.c_uint32(dim),
            ctypes.c_uint32(pool_capacity),
        )
        if not handle:
            raise VveslinError(-1, "vveslin_brain_create returned null")
        self._handle: int | None = int(handle)

    @property
    def handle(self) -> int:
        if self._handle is None:
            raise VveslinError(-2, "Brain handle is closed")
        return self._handle

    @property
    def lib(self) -> ctypes.CDLL:
        return self._lib

    def close(self) -> None:
        if self._handle is not None:
            self._lib.vveslin_brain_destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> Brain:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self.close()

    def step(self, vector: Sequence[float], *, grounded: bool = True) -> StepResult:
        """Execute one cognitive tick across the tri-hemisphere runtime."""
        n = len(vector)
        if n != self._dim:
            raise ValueError(f"expected vector of len {self._dim}, got {n}")
        arr = (ctypes.c_float * n)(*[float(x) for x in vector])
        result = StepResult()
        rc = int(
            self._lib.vveslin_brain_step(
                ctypes.c_void_p(self.handle),
                arr,
                ctypes.c_size_t(n),
                ctypes.c_uint8(1 if grounded else 0),
                ctypes.byref(result),
            )
        )
        if rc != 0:
            raise VveslinError(rc, "vveslin_brain_step failed")
        return result

    def add_goal(self, mission: str, priority: int = 50) -> int:
        """Decompose a 5-layer C3/HTN mission goal and return its root goal id."""
        raw = mission.encode("utf-8")
        if not raw:
            raise ValueError("mission must be non-empty")
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        goal_id = ctypes.c_uint64(0)
        rc = int(
            self._lib.vveslin_brain_add_goal(
                ctypes.c_void_p(self.handle),
                buf,
                ctypes.c_size_t(len(raw)),
                ctypes.c_uint32(priority),
                ctypes.byref(goal_id),
            )
        )
        if rc != 0:
            raise VveslinError(rc, "vveslin_brain_add_goal failed")
        return int(goal_id.value)

    def save_snapshot(self, path: str | os.PathLike[str]) -> None:
        """Persist a canonical `.vveslin` binary snapshot to `path`."""
        raw = os.fspath(path).encode("utf-8")
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        rc = int(
            self._lib.vveslin_brain_save_snapshot(
                ctypes.c_void_p(self.handle),
                buf,
                ctypes.c_size_t(len(raw)),
            )
        )
        if rc != 0:
            raise VveslinError(rc, "vveslin_brain_save_snapshot failed")

    def load_snapshot(self, path: str | os.PathLike[str]) -> None:
        """Restore weights and tick/epoch state from a `.vveslin` snapshot."""
        raw = os.fspath(path).encode("utf-8")
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        rc = int(
            self._lib.vveslin_brain_load_snapshot(
                ctypes.c_void_p(self.handle),
                buf,
                ctypes.c_size_t(len(raw)),
            )
        )
        if rc != 0:
            raise VveslinError(rc, "vveslin_brain_load_snapshot failed")
