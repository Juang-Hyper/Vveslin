#![deny(clippy::undocumented_unsafe_blocks)]
//! Zero-Dependency C-ABI Shared Library (`vveslin-ffi`).
//!
//! Exposes opaque handles (`VveslinBrainHandle`), POD `#[repr(C)]` structs,
//! and version/alignment handshake entrypoints consumable from Python `ctypes`
//! or any C caller. All raw pointer dereferences are null-checked and every
//! `unsafe` block carries an explicit `// SAFETY:` invariant.

use std::path::PathBuf;

use vveslin_core::BrainRuntime;

/// Canonical ABI magic (`"VVES"`).
pub const ABI_MAGIC: u32 = 0x5656_4553;
/// Packed v0.0.0 ABI version `(major << 16) | (minor << 8) | patch`.
pub const ABI_VERSION_PACKED: u32 = 0x0000_0000;

pub const ERR_OK: i32 = 0;
pub const ERR_NULL_PTR: i32 = -1;
pub const ERR_INVALID_ARG: i32 = -2;
pub const ERR_RUNTIME: i32 = -3;
pub const ERR_PANIC: i32 = -4;

/// Opaque handle owning a [`BrainRuntime`] on the heap.
pub struct VveslinBrainHandle {
    runtime: BrainRuntime,
}

/// C-ABI handshake descriptor verifying magic, version, and struct sizes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VveslinAbiHeader {
    pub magic: u32,
    pub version_major: u16,
    pub version_minor: u16,
    pub version_patch: u16,
    pub reserved: u16,
    pub header_size: u32,
    pub step_result_size: u32,
    pub telemetry_size: u32,
}

/// C-ABI result struct populated by `vveslin_brain_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VveslinStepResult {
    pub tick: u64,
    pub slot_id: u64,
    pub replay_digest: u64,
    pub confidence: f32,
    pub surprise: f32,
    pub verified: u8,
    pub used_fast_path: u8,
    pub rollback_count: u16,
    pub active_experts: u32,
}

/// C-ABI telemetry snapshot struct populated by `vveslin_brain_telemetry`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VveslinTelemetry {
    pub tick: u64,
    pub epoch: u64,
    pub free_slots: u64,
    pub total_slots: u64,
    pub recorder_len: u64,
    pub replay_digest: u64,
    pub ece: f32,
    pub cortisol_caution: f32,
    pub urgency: f32,
    pub gpu_driver_detected: u8,
    pub healthy: u8,
    pub reserved: u16,
}

/// Returns the packed ABI version (`0x0000_0000` for `v0.0.0`).
#[unsafe(no_mangle)]
pub extern "C" fn vveslin_abi_version() -> u32 {
    ABI_VERSION_PACKED
}

/// Populates `out_header` with ABI magic, version, and `#[repr(C)]` struct sizes.
///
/// # Safety
/// `out_header` must be a valid, aligned, writable pointer to [`VveslinAbiHeader`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_abi_handshake(out_header: *mut VveslinAbiHeader) -> i32 {
    if out_header.is_null() {
        return ERR_NULL_PTR;
    }
    let header = VveslinAbiHeader {
        magic: ABI_MAGIC,
        version_major: 0,
        version_minor: 0,
        version_patch: 0,
        reserved: 0,
        header_size: std::mem::size_of::<VveslinAbiHeader>() as u32,
        step_result_size: std::mem::size_of::<VveslinStepResult>() as u32,
        telemetry_size: std::mem::size_of::<VveslinTelemetry>() as u32,
    };
    // SAFETY: `out_header` was checked non-null and points to a `VveslinAbiHeader`
    // allocated by the caller for the duration of this call.
    unsafe {
        out_header.write(header);
    }
    ERR_OK
}

/// Allocates and initializes a new [`VveslinBrainHandle`]. Returns null on error.
#[unsafe(no_mangle)]
pub extern "C" fn vveslin_brain_create(dim: u32, pool_capacity: u32) -> *mut VveslinBrainHandle {
    let created = std::panic::catch_unwind(|| {
        BrainRuntime::new(dim as usize, pool_capacity as usize)
            .map(|runtime| Box::into_raw(Box::new(VveslinBrainHandle { runtime })))
    });
    match created {
        Ok(Ok(ptr)) => ptr,
        _ => std::ptr::null_mut(),
    }
}

/// Frees a [`VveslinBrainHandle`] previously returned by [`vveslin_brain_create`].
///
/// # Safety
/// `handle` must be either null or a live pointer returned by `vveslin_brain_create`
/// that has not yet been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_destroy(handle: *mut VveslinBrainHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY: `handle` is non-null and was created via `Box::into_raw` in
    // `vveslin_brain_create`; caller guarantees exclusive ownership on destroy.
    unsafe {
        drop(Box::from_raw(handle));
    }
}

/// Runs one cognitive tick over `input_ptr[0..input_len]`.
///
/// # Safety
/// `handle` and `out_report` must be valid writable pointers, and `input_ptr`
/// must point to `input_len` readable `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_step(
    handle: *mut VveslinBrainHandle,
    input_ptr: *const f32,
    input_len: usize,
    grounded: u8,
    out_report: *mut VveslinStepResult,
) -> i32 {
    if handle.is_null() || input_ptr.is_null() || out_report.is_null() {
        return ERR_NULL_PTR;
    }
    if input_len == 0 {
        return ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees `handle` is a live `VveslinBrainHandle` and
    // `input_ptr` is valid for `input_len` contiguous `f32` elements.
    let (brain, slice) = unsafe {
        (
            &mut (*handle).runtime,
            std::slice::from_raw_parts(input_ptr, input_len),
        )
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        brain.step_tick(slice, grounded != 0)
    }));
    match result {
        Ok(Ok(r)) => {
            let pod = VveslinStepResult {
                tick: r.tick,
                slot_id: r.slot_id,
                replay_digest: r.replay_digest,
                confidence: r.confidence,
                surprise: r.surprise,
                verified: u8::from(r.verified),
                used_fast_path: u8::from(r.used_fast_path),
                rollback_count: r.rollback_count,
                active_experts: r.active_experts,
            };
            // SAFETY: `out_report` was verified non-null and caller-owned.
            unsafe {
                out_report.write(pod);
            }
            ERR_OK
        }
        Ok(Err(_)) => ERR_RUNTIME,
        Err(_) => ERR_PANIC,
    }
}

/// Adds a 5-layer C3/HTN mission goal to the runtime.
///
/// # Safety
/// `handle`, `mission_utf8` (`mission_len` bytes), and `out_goal_id` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_add_goal(
    handle: *mut VveslinBrainHandle,
    mission_utf8: *const u8,
    mission_len: usize,
    priority: u32,
    out_goal_id: *mut u64,
) -> i32 {
    if handle.is_null() || mission_utf8.is_null() || out_goal_id.is_null() {
        return ERR_NULL_PTR;
    }
    if mission_len == 0 {
        return ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees `handle` is live and `mission_utf8` covers `mission_len` bytes.
    let (brain, bytes) = unsafe {
        (
            &mut (*handle).runtime,
            std::slice::from_raw_parts(mission_utf8, mission_len),
        )
    };
    let Ok(mission) = std::str::from_utf8(bytes) else {
        return ERR_INVALID_ARG;
    };
    match brain.add_mission(mission, priority) {
        Ok(goal_id) => {
            // SAFETY: `out_goal_id` was verified non-null and writable.
            unsafe {
                out_goal_id.write(goal_id);
            }
            ERR_OK
        }
        Err(_) => ERR_RUNTIME,
    }
}

/// Reads an out-of-band telemetry snapshot from `handle`.
///
/// # Safety
/// `handle` and `out_telemetry` must be valid, non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_telemetry(
    handle: *mut VveslinBrainHandle,
    out_telemetry: *mut VveslinTelemetry,
) -> i32 {
    if handle.is_null() || out_telemetry.is_null() {
        return ERR_NULL_PTR;
    }
    // SAFETY: Caller guarantees `handle` points to a live `VveslinBrainHandle`.
    let brain = unsafe { &(*handle).runtime };
    let t = brain.telemetry();
    let pod = VveslinTelemetry {
        tick: t.tick,
        epoch: t.epoch,
        free_slots: t.free_slots as u64,
        total_slots: t.total_slots as u64,
        recorder_len: t.recorder_len as u64,
        replay_digest: t.replay_digest,
        ece: t.ece,
        cortisol_caution: t.cortisol_caution,
        urgency: t.urgency,
        gpu_driver_detected: u8::from(t.gpu_driver_detected),
        healthy: u8::from(t.healthy),
        reserved: 0,
    };
    // SAFETY: `out_telemetry` was verified non-null and writable.
    unsafe {
        out_telemetry.write(pod);
    }
    ERR_OK
}

/// Saves a `.vveslin` snapshot to the UTF-8 path `path_utf8[0..path_len]`.
///
/// # Safety
/// `handle` and `path_utf8` (`path_len` bytes) must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_save_snapshot(
    handle: *mut VveslinBrainHandle,
    path_utf8: *const u8,
    path_len: usize,
) -> i32 {
    if handle.is_null() || path_utf8.is_null() {
        return ERR_NULL_PTR;
    }
    if path_len == 0 {
        return ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees `handle` is live and `path_utf8` has `path_len` bytes.
    let (brain, bytes) = unsafe {
        (
            &(*handle).runtime,
            std::slice::from_raw_parts(path_utf8, path_len),
        )
    };
    let Ok(path_str) = std::str::from_utf8(bytes) else {
        return ERR_INVALID_ARG;
    };
    match brain.save_snapshot(&PathBuf::from(path_str)) {
        Ok(()) => ERR_OK,
        Err(_) => ERR_RUNTIME,
    }
}

/// Loads a `.vveslin` snapshot from the UTF-8 path `path_utf8[0..path_len]`.
///
/// # Safety
/// `handle` and `path_utf8` (`path_len` bytes) must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_load_snapshot(
    handle: *mut VveslinBrainHandle,
    path_utf8: *const u8,
    path_len: usize,
) -> i32 {
    if handle.is_null() || path_utf8.is_null() {
        return ERR_NULL_PTR;
    }
    if path_len == 0 {
        return ERR_INVALID_ARG;
    }
    // SAFETY: Caller guarantees `handle` is live and `path_utf8` has `path_len` bytes.
    let (brain, bytes) = unsafe {
        (
            &mut (*handle).runtime,
            std::slice::from_raw_parts(path_utf8, path_len),
        )
    };
    let Ok(path_str) = std::str::from_utf8(bytes) else {
        return ERR_INVALID_ARG;
    };
    match brain.load_snapshot(&PathBuf::from(path_str)) {
        Ok(()) => ERR_OK,
        Err(_) => ERR_RUNTIME,
    }
}

/// Writes the current Flight Recorder deterministic replay digest into `out_digest`.
///
/// # Safety
/// `handle` and `out_digest` must be valid, non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vveslin_brain_replay_digest(
    handle: *mut VveslinBrainHandle,
    out_digest: *mut u64,
) -> i32 {
    if handle.is_null() || out_digest.is_null() {
        return ERR_NULL_PTR;
    }
    // SAFETY: Caller guarantees `handle` is live and `out_digest` is writable.
    unsafe {
        out_digest.write((*handle).runtime.replay_digest());
    }
    ERR_OK
}
