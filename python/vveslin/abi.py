"""Zero-dependency ctypes bindings and C-ABI struct layouts for `vveslin_ffi`."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ABI_MAGIC = 0x5656_4553  # "VVES"
ABI_VERSION_MAJOR = 0
ABI_VERSION_MINOR = 0
ABI_VERSION_PATCH = 0


class AbiHeader(ctypes.Structure):
    """Handshake header returned by `vveslin_abi_handshake`."""

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version_major", ctypes.c_uint16),
        ("version_minor", ctypes.c_uint16),
        ("version_patch", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("header_size", ctypes.c_uint32),
        ("step_result_size", ctypes.c_uint32),
        ("telemetry_size", ctypes.c_uint32),
    ]


class StepResult(ctypes.Structure):
    """Summary returned by a single cognitive tick (`vveslin_brain_step`)."""

    _fields_ = [
        ("tick", ctypes.c_uint64),
        ("slot_id", ctypes.c_uint64),
        ("replay_digest", ctypes.c_uint64),
        ("confidence", ctypes.c_float),
        ("surprise", ctypes.c_float),
        ("verified", ctypes.c_uint8),
        ("used_fast_path", ctypes.c_uint8),
        ("rollback_count", ctypes.c_uint16),
        ("active_experts", ctypes.c_uint32),
    ]


class TelemetrySnapshot(ctypes.Structure):
    """Live out-of-band telemetry snapshot (`vveslin_brain_telemetry`)."""

    _fields_ = [
        ("tick", ctypes.c_uint64),
        ("epoch", ctypes.c_uint64),
        ("free_slots", ctypes.c_uint64),
        ("total_slots", ctypes.c_uint64),
        ("recorder_len", ctypes.c_uint64),
        ("replay_digest", ctypes.c_uint64),
        ("ece", ctypes.c_float),
        ("cortisol_caution", ctypes.c_float),
        ("urgency", ctypes.c_float),
        ("gpu_driver_detected", ctypes.c_uint8),
        ("healthy", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
    ]


def _default_lib_name() -> str:
    if sys.platform == "win32":
        return "vveslin_ffi.dll"
    if sys.platform == "darwin":
        return "libvveslin_ffi.dylib"
    return "libvveslin_ffi.so"


def resolve_library_path(lib_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the path to the `vveslin_ffi` shared library."""
    if lib_path is not None:
        return Path(lib_path).resolve()
    env_path = os.environ.get("VVESLIN_LIB_PATH")
    if env_path:
        return Path(env_path).resolve()
    repo_root = Path(__file__).resolve().parent.parent.parent
    lib_name = _default_lib_name()
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / lib_name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {lib_name}; build `vveslin-ffi` or set VVESLIN_LIB_PATH"
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.vveslin_abi_version.argtypes = []
    lib.vveslin_abi_version.restype = ctypes.c_uint32

    lib.vveslin_abi_handshake.argtypes = [ctypes.POINTER(AbiHeader)]
    lib.vveslin_abi_handshake.restype = ctypes.c_int32

    lib.vveslin_brain_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.vveslin_brain_create.restype = ctypes.c_void_p

    lib.vveslin_brain_destroy.argtypes = [ctypes.c_void_p]
    lib.vveslin_brain_destroy.restype = None

    lib.vveslin_brain_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.POINTER(StepResult),
    ]
    lib.vveslin_brain_step.restype = ctypes.c_int32

    lib.vveslin_brain_add_goal.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.vveslin_brain_add_goal.restype = ctypes.c_int32

    lib.vveslin_brain_telemetry.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TelemetrySnapshot),
    ]
    lib.vveslin_brain_telemetry.restype = ctypes.c_int32

    lib.vveslin_brain_save_snapshot.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    lib.vveslin_brain_save_snapshot.restype = ctypes.c_int32

    lib.vveslin_brain_load_snapshot.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    lib.vveslin_brain_load_snapshot.restype = ctypes.c_int32

    lib.vveslin_brain_replay_digest.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.vveslin_brain_replay_digest.restype = ctypes.c_int32


def load_library(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Load `vveslin_ffi` and verify ABI magic, version, and struct sizes."""
    resolved = resolve_library_path(lib_path)
    lib = ctypes.CDLL(str(resolved))
    _configure_signatures(lib)

    header = AbiHeader()
    rc = lib.vveslin_abi_handshake(ctypes.byref(header))
    if rc != 0:
        raise RuntimeError(f"vveslin_abi_handshake failed with code {rc}")
    if header.magic != ABI_MAGIC:
        raise RuntimeError(f"ABI magic mismatch: {header.magic:#x} != {ABI_MAGIC:#x}")
    if (
        header.version_major != ABI_VERSION_MAJOR
        or header.version_minor != ABI_VERSION_MINOR
        or header.version_patch != ABI_VERSION_PATCH
    ):
        raise RuntimeError(
            "ABI version mismatch: "
            f"{header.version_major}.{header.version_minor}.{header.version_patch}"
        )
    if header.header_size != ctypes.sizeof(AbiHeader):
        raise RuntimeError(
            f"AbiHeader size mismatch: {header.header_size} != {ctypes.sizeof(AbiHeader)}"
        )
    if header.step_result_size != ctypes.sizeof(StepResult):
        raise RuntimeError(
            f"StepResult size mismatch: {header.step_result_size} != {ctypes.sizeof(StepResult)}"
        )
    if header.telemetry_size != ctypes.sizeof(TelemetrySnapshot):
        raise RuntimeError(
            "TelemetrySnapshot size mismatch: "
            f"{header.telemetry_size} != {ctypes.sizeof(TelemetrySnapshot)}"
        )
    return lib


def abi_version(lib: ctypes.CDLL) -> tuple[int, int, int]:
    """Decode the packed `u32` ABI version `(major, minor, patch)`."""
    packed = int(lib.vveslin_abi_version())
    return ((packed >> 16) & 0xFF, (packed >> 8) & 0xFF, packed & 0xFF)
