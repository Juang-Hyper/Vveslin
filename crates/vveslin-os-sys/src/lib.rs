//! Raw, zero-dependency OS bindings for `vveslin`.
//!
//! The crate exposes exactly two primitives, with identical APIs on every
//! supported platform:
//!
//! * [`RawMmap`] — a read/write, file-backed memory mapping.
//! * [`DynamicLibrary`] — a minimal dynamic loader wrapper.
//!
//! Each backend is declared by hand against the platform C API so the crate
//! keeps a zero dependency footprint. Every `unsafe` operation carries a
//! `// SAFETY:` justification, enforced by the lint below.

#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(windows)]
mod windows;

#[cfg(windows)]
pub use windows::{DynamicLibrary, RawMmap};

#[cfg(unix)]
mod unix;

#[cfg(unix)]
pub use unix::{DynamicLibrary, RawMmap};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Size of the mapping exercised by the round-trip test.
    const MAP_LEN: usize = 4096;

    /// Leading sentinel bytes, chosen so a zero-filled file cannot pass.
    const MAGIC: &[u8; 8] = b"VVESLIN\x00";

    /// Arbitrary body written after the magic bytes.
    const PAYLOAD: &[u8] = b"zero-copy exchange pool: payload bytes";

    /// Monotonic counter so concurrently running tests never collide on a path.
    static COUNTER: AtomicU32 = AtomicU32::new(0);

    /// Builds a unique, process-agnostic path inside the system temp directory.
    fn temp_path(stem: &str) -> PathBuf {
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "vveslin-os-sys-{stem}-{}-{unique}.bin",
            std::process::id()
        ))
    }

    #[test]
    fn raw_mmap_roundtrip_and_flush() {
        let path = temp_path("roundtrip");
        let _ = fs::remove_file(&path);

        // `RawMmap::open_rw` maps an existing file on every backend, so the
        // file is created up front.
        fs::File::create(&path).expect("temp file should be creatable");

        let expected: Vec<u8> = MAGIC
            .iter()
            .copied()
            .chain(PAYLOAD.iter().copied())
            .collect();

        {
            let mut map =
                RawMmap::open_rw(&path, MAP_LEN).expect("open_rw should map the temp file");
            assert_eq!(map.len(), MAP_LEN);
            assert!(!map.is_empty());

            map.as_mut_slice()[..expected.len()].copy_from_slice(&expected);
            map.flush().expect("flush should succeed");

            // The bytes must be visible through the live mapping as well.
            assert_eq!(&map.as_slice()[..expected.len()], expected.as_slice());
        }

        // The mapping is dropped (and unmapped) here; reopen and verify.
        let on_disk = fs::read(&path).expect("temp file should still exist after drop");
        assert_eq!(on_disk.len(), MAP_LEN);
        assert_eq!(&on_disk[..expected.len()], expected.as_slice());

        {
            let map = RawMmap::open_rw(&path, MAP_LEN).expect("reopen should remap the temp file");
            assert_eq!(map.len(), MAP_LEN);
            assert_eq!(&map.as_slice()[..expected.len()], expected.as_slice());
        }

        fs::remove_file(&path).expect("temp file should be removable");
        assert!(!path.exists(), "temp file should have been removed");
    }

    #[test]
    fn dynamic_library_missing_returns_err() {
        let result = DynamicLibrary::open("nonexistent_vveslin_driver_xyz.dll");
        assert!(
            result.is_err(),
            "opening a nonexistent library must return Err"
        );
    }
}
