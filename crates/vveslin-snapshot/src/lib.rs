//! `vveslin-snapshot` — the `.vveslin` single-file binary snapshot format and
//! hot-swap LoRA adapter support.
//!
//! # Wire format
//!
//! ```text
//! +---------------------------------------------------------------+
//! | magic        : 8 bytes  = b"VVESLIN0"                          |
//! | version      : u32 LE   = 0x0000_0000  (v0.0.0)                |
//! | tick         : u64 LE                                          |
//! | epoch        : u64 LE                                          |
//! | base_weights : u32 LE len + len * f32 LE                       |
//! | fast_weights : u32 LE len + len * f32 LE                       |
//! | dirty_pages  : u32 LE count + count * (u32 id, u32 len, bytes)  |
//! | loras        : u32 LE count + count * LoraAdapter              |
//! | crc32        : u32 LE  (over every preceding byte)             |
//! +---------------------------------------------------------------+
//! ```
//!
//! Every numeric field is written with `to_le_bytes` and read back with
//! `from_le_bytes`, so a snapshot produced on Windows 11 is *bit-exact*
//! identical to one produced on Linux. The trailing CRC32 (from
//! [`vveslin_memory::crc32`]) covers the whole payload, which makes single-bit
//! corruption detectable and rejects tampered files.
//!
//! LoRA adapters are *additive*: [`LoraAdapter::delta`] and
//! [`apply_lora_view`] never mutate the base weights, which is what makes
//! hot-swapping safe.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// File magic: eight ASCII bytes identifying a `.vveslin` snapshot.
pub const MAGIC: &[u8; 8] = b"VVESLIN0";

/// Current format version (`v0.0.0`).
pub const FORMAT_VERSION: u32 = 0x0000_0000;

/// Length of the fixed header (`magic` + `version`).
pub const HEADER_LEN: usize = MAGIC.len() + 4;

/// Length of the trailing CRC32 checksum.
pub const CHECKSUM_LEN: usize = 4;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Everything that can go wrong while encoding, decoding, or applying a
/// snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    /// The file does not start with [`MAGIC`].
    InvalidMagic,
    /// The header version is not [`FORMAT_VERSION`].
    UnsupportedVersion,
    /// The trailing CRC32 does not match the payload (tampering / bit-rot).
    ChecksumMismatch,
    /// The byte stream ended before all declared fields could be read.
    TruncatedPayload,
    /// I/O failure or a semantically invalid field.
    Io(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SnapshotError::InvalidMagic => write!(f, "invalid .vveslin magic"),
            SnapshotError::UnsupportedVersion => write!(f, "unsupported .vveslin format version"),
            SnapshotError::ChecksumMismatch => write!(f, "crc32 checksum mismatch"),
            SnapshotError::TruncatedPayload => write!(f, "truncated .vveslin payload"),
            SnapshotError::Io(msg) => write!(f, "snapshot i/o error: {msg}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

// ---------------------------------------------------------------------------
// LoRA adapter
// ---------------------------------------------------------------------------

/// A hot-swappable low-rank adapter: `W' = W + (alpha / rank) * B * A`.
///
/// `a_weights` is the `rank x cols` down-projection matrix, `b_weights` is the
/// `rows x rank` up-projection matrix. The base weights are never touched.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapter {
    /// Human readable adapter name (e.g. `"code-review-v3"`).
    pub name: String,
    /// Low-rank dimension `r`.
    pub rank: usize,
    /// Output rows of the adapted weight matrix.
    pub rows: usize,
    /// Output columns of the adapted weight matrix.
    pub cols: usize,
    /// LoRA scaling factor.
    pub alpha: f32,
    /// Down-projection, `rank * cols` values in row-major order.
    pub a_weights: Vec<f32>,
    /// Up-projection, `rows * rank` values in row-major order.
    pub b_weights: Vec<f32>,
}

impl LoraAdapter {
    /// Builds a new adapter from its parts.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        rank: usize,
        rows: usize,
        cols: usize,
        alpha: f32,
        a_weights: Vec<f32>,
        b_weights: Vec<f32>,
    ) -> Self {
        Self {
            name: name.into(),
            rank,
            rows,
            cols,
            alpha,
            a_weights,
            b_weights,
        }
    }

    /// Number of `A` values required for the declared shape.
    pub fn expected_a_len(&self) -> usize {
        self.rank * self.cols
    }

    /// Number of `B` values required for the declared shape.
    pub fn expected_b_len(&self) -> usize {
        self.rows * self.rank
    }

    /// `true` when `rank >= 1` and both matrices match the declared shape.
    pub fn is_shape_valid(&self) -> bool {
        self.rank >= 1
            && self.a_weights.len() == self.expected_a_len()
            && self.b_weights.len() == self.expected_b_len()
    }

    /// Scaling term applied to `B * A`.
    pub fn scale(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / self.rank as f32
        }
    }

    /// Computes the additive delta `(alpha / rank) * B * A` (`rows * cols`
    /// values, row-major). Returns an empty vector if the shape is invalid.
    ///
    /// This is a pure function: no base weight is read or written.
    pub fn delta(&self) -> Vec<f32> {
        if !self.is_shape_valid() {
            return Vec::new();
        }

        let scale = self.scale();
        let mut out = vec![0.0f32; self.rows * self.cols];

        for row in 0..self.rows {
            for col in 0..self.cols {
                let mut acc = 0.0f32;
                for k in 0..self.rank {
                    let b = self.b_weights[row * self.rank + k];
                    let a = self.a_weights[k * self.cols + col];
                    acc += b * a;
                }
                out[row * self.cols + col] = scale * acc;
            }
        }

        out
    }
}

// ---------------------------------------------------------------------------
// Snapshot
// ---------------------------------------------------------------------------

/// A complete, self-contained brain snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct BrainSnapshot {
    /// Logical brain tick at save time.
    pub tick: u64,
    /// Training epoch at save time.
    pub epoch: u64,
    /// Consolidated base weights (never mutated by LoRA swaps).
    pub base_weights: Vec<f32>,
    /// Fast / working-set weights.
    pub fast_weights: Vec<f32>,
    /// Incremental dirty pages: `(page_id, raw bytes)`.
    pub dirty_pages: Vec<(u32, Vec<u8>)>,
    /// Adapters attached to this snapshot.
    pub loras: Vec<LoraAdapter>,
}

impl BrainSnapshot {
    /// Creates an empty snapshot.
    pub fn new(tick: u64, epoch: u64) -> Self {
        Self {
            tick,
            epoch,
            base_weights: Vec::new(),
            fast_weights: Vec::new(),
            dirty_pages: Vec::new(),
            loras: Vec::new(),
        }
    }

    /// Serializes the snapshot into canonical `.vveslin` bytes.
    ///
    /// Output is deterministic (dirty pages are sorted by page id), which is
    /// what guarantees Win11 <-> Linux bit-exact parity.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();

        out.extend_from_slice(MAGIC);
        push_u32(&mut out, FORMAT_VERSION);
        push_u64(&mut out, self.tick);
        push_u64(&mut out, self.epoch);

        push_f32_slice(&mut out, &self.base_weights);
        push_f32_slice(&mut out, &self.fast_weights);

        let mut pages: Vec<&(u32, Vec<u8>)> = self.dirty_pages.iter().collect();
        pages.sort_by_key(|(id, _)| *id);
        push_u32(&mut out, pages.len() as u32);
        for (id, page) in pages {
            push_u32(&mut out, *id);
            push_u32(&mut out, page.len() as u32);
            out.extend_from_slice(page);
        }

        push_u32(&mut out, self.loras.len() as u32);
        for lora in &self.loras {
            push_str(&mut out, &lora.name);
            push_u32(&mut out, u32::try_from(lora.rank).unwrap_or(u32::MAX));
            push_u32(&mut out, u32::try_from(lora.rows).unwrap_or(u32::MAX));
            push_u32(&mut out, u32::try_from(lora.cols).unwrap_or(u32::MAX));
            push_f32(&mut out, lora.alpha);
            push_f32_slice(&mut out, &lora.a_weights);
            push_f32_slice(&mut out, &lora.b_weights);
        }

        let crc = vveslin_memory::crc32(&out);
        push_u32(&mut out, crc);
        out
    }

    /// Parses `.vveslin` bytes back into a snapshot.
    ///
    /// Order of validation: magic -> version -> CRC32 -> body.
    pub fn decode(bytes: &[u8]) -> Result<Self, SnapshotError> {
        if bytes.len() < HEADER_LEN + CHECKSUM_LEN {
            // Distinguish "not our file" from "our file, but cut short".
            if bytes.len() >= MAGIC.len() && &bytes[..MAGIC.len()] != MAGIC {
                return Err(SnapshotError::InvalidMagic);
            }
            if bytes.len() >= MAGIC.len() {
                return Err(SnapshotError::TruncatedPayload);
            }
            return Err(SnapshotError::InvalidMagic);
        }

        if &bytes[..MAGIC.len()] != MAGIC {
            return Err(SnapshotError::InvalidMagic);
        }

        let mut header = Cursor::new(bytes);
        header.take(MAGIC.len())?;
        let version = header.u32()?;
        if version != FORMAT_VERSION {
            return Err(SnapshotError::UnsupportedVersion);
        }

        let (body, checksum_bytes) = bytes.split_at(bytes.len() - CHECKSUM_LEN);
        let mut crc_cursor = Cursor::new(checksum_bytes);
        let stored_crc = crc_cursor.u32()?;
        if vveslin_memory::crc32(body) != stored_crc {
            return Err(SnapshotError::ChecksumMismatch);
        }

        let mut cur = Cursor::new(&body[HEADER_LEN..]);
        let tick = cur.u64()?;
        let epoch = cur.u64()?;
        let base_weights = cur.f32_vec()?;
        let fast_weights = cur.f32_vec()?;

        let page_count = cur.u32()? as usize;
        let mut dirty_pages = Vec::with_capacity(page_count.min(1024));
        for _ in 0..page_count {
            let id = cur.u32()?;
            let len = cur.u32()? as usize;
            let page = cur.take(len)?.to_vec();
            dirty_pages.push((id, page));
        }

        let lora_count = cur.u32()? as usize;
        let mut loras = Vec::with_capacity(lora_count.min(1024));
        for _ in 0..lora_count {
            let name = cur.string()?;
            let rank = cur.u32()? as usize;
            let rows = cur.u32()? as usize;
            let cols = cur.u32()? as usize;
            let alpha = cur.f32()?;
            let a_weights = cur.f32_vec()?;
            let b_weights = cur.f32_vec()?;
            let lora = LoraAdapter {
                name,
                rank,
                rows,
                cols,
                alpha,
                a_weights,
                b_weights,
            };
            if !lora.is_shape_valid() {
                return Err(SnapshotError::Io(format!(
                    "lora `{}` has shape r={} rows={} cols={} but A={} B={} values",
                    lora.name,
                    lora.rank,
                    lora.rows,
                    lora.cols,
                    lora.a_weights.len(),
                    lora.b_weights.len()
                )));
            }
            loras.push(lora);
        }

        if !cur.is_empty() {
            return Err(SnapshotError::TruncatedPayload);
        }

        Ok(Self {
            tick,
            epoch,
            base_weights,
            fast_weights,
            dirty_pages,
            loras,
        })
    }

    /// Writes the snapshot to `path`. On Windows the file is written with a
    /// `tmp` sibling first so a crash cannot leave a half-written snapshot.
    pub fn save_to_path(&self, path: &Path) -> Result<(), SnapshotError> {
        let bytes = self.encode();
        let tmp = path.with_extension("vveslin.tmp");
        std::fs::write(&tmp, &bytes).map_err(io_err)?;
        std::fs::rename(&tmp, path).map_err(io_err)?;
        Ok(())
    }

    /// Reads a snapshot from `path`.
    pub fn load_from_path(path: &Path) -> Result<Self, SnapshotError> {
        let bytes = std::fs::read(path).map_err(io_err)?;
        Self::decode(&bytes)
    }

    /// Merges an incremental dirty-page checkpoint into this snapshot.
    ///
    /// Pages are keyed by id: an existing page with the same id is replaced,
    /// new ids are inserted, and the result stays sorted by page id so that
    /// re-encoding remains canonical.
    pub fn apply_dirty_checkpoint(&mut self, dirty_pages: Vec<(u32, Vec<u8>)>) {
        let mut merged: BTreeMap<u32, Vec<u8>> = self.dirty_pages.iter().cloned().collect();
        for (id, page) in dirty_pages {
            merged.insert(id, page);
        }
        self.dirty_pages = merged.into_iter().collect();
    }

    /// Total number of bytes held by dirty pages.
    pub fn dirty_bytes(&self) -> usize {
        self.dirty_pages.iter().map(|(_, p)| p.len()).sum()
    }
}

/// Computes `base_weights + lora.delta()` into a **new** buffer.
///
/// The input slice is borrowed immutably, which statically proves that
/// hot-swapping an adapter cannot corrupt the base weights.
pub fn apply_lora_view(
    base_weights: &[f32],
    lora: &LoraAdapter,
) -> Result<Vec<f32>, SnapshotError> {
    if !lora.is_shape_valid() {
        return Err(SnapshotError::Io(format!(
            "lora `{}` has invalid shape (r={}, rows={}, cols={}, A={}, B={})",
            lora.name,
            lora.rank,
            lora.rows,
            lora.cols,
            lora.a_weights.len(),
            lora.b_weights.len()
        )));
    }

    let expected = lora.rows * lora.cols;
    if base_weights.len() != expected {
        return Err(SnapshotError::Io(format!(
            "base weight length {} does not match lora `{}` shape {}x{}",
            base_weights.len(),
            lora.name,
            lora.rows,
            lora.cols
        )));
    }

    let delta = lora.delta();
    Ok(base_weights
        .iter()
        .zip(delta.iter())
        .map(|(base, d)| base + d)
        .collect())
}

// ---------------------------------------------------------------------------
// Low-level helpers
// ---------------------------------------------------------------------------

fn io_err(err: std::io::Error) -> SnapshotError {
    SnapshotError::Io(err.to_string())
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32_slice(out: &mut Vec<u8>, values: &[f32]) {
    push_u32(out, values.len() as u32);
    for value in values {
        push_f32(out, *value);
    }
}

fn push_str(out: &mut Vec<u8>, value: &str) {
    push_u32(out, value.len() as u32);
    out.extend_from_slice(value.as_bytes());
}

/// Bounds-checked little-endian reader.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], SnapshotError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(SnapshotError::TruncatedPayload)?;
        if end > self.buf.len() {
            return Err(SnapshotError::TruncatedPayload);
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, SnapshotError> {
        let raw = self.take(4)?;
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(raw);
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64, SnapshotError> {
        let raw = self.take(8)?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(raw);
        Ok(u64::from_le_bytes(bytes))
    }

    fn f32(&mut self) -> Result<f32, SnapshotError> {
        Ok(f32::from_le_bytes(self.u32()?.to_le_bytes()))
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>, SnapshotError> {
        let len = self.u32()? as usize;
        let mut values = Vec::with_capacity(len.min(1 << 20));
        for _ in 0..len {
            values.push(self.f32()?);
        }
        Ok(values)
    }

    fn string(&mut self) -> Result<String, SnapshotError> {
        let len = self.u32()? as usize;
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|_| SnapshotError::Io("lora name is not valid utf-8".to_string()))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lora() -> LoraAdapter {
        LoraAdapter::new(
            "code-review-v3",
            2,
            2,
            3,
            4.0,
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            vec![1.0, -1.0, 0.5, 2.0],
        )
    }

    fn sample_snapshot() -> BrainSnapshot {
        BrainSnapshot {
            tick: 0xDEAD_BEEF_0000_0001,
            epoch: 42,
            base_weights: vec![0.5, -1.25, 3.0, 0.0, 7.5, -0.125],
            fast_weights: vec![1.0, 2.0, 3.0],
            dirty_pages: vec![(1, vec![0xAA, 0xBB]), (3, vec![0xCC])],
            loras: vec![sample_lora()],
        }
    }

    #[test]
    fn t14_1_bit_exact_round_trip() {
        let original = sample_snapshot();
        let bytes = original.encode();

        // Header is stable and little-endian.
        assert_eq!(&bytes[..8], MAGIC);
        assert_eq!(&bytes[8..12], &FORMAT_VERSION.to_le_bytes());

        // CRC32 covers everything before itself.
        let (body, crc_bytes) = bytes.split_at(bytes.len() - CHECKSUM_LEN);
        let mut crc = [0u8; 4];
        crc.copy_from_slice(crc_bytes);
        assert_eq!(vveslin_memory::crc32(body), u32::from_le_bytes(crc));

        let decoded = BrainSnapshot::decode(&bytes).expect("valid snapshot");
        assert_eq!(decoded, original);

        // Encoding is deterministic -> bit-exact cross platform parity.
        assert_eq!(decoded.encode(), bytes);
    }

    #[test]
    fn t14_1b_dirty_page_order_is_canonical() {
        let mut a = sample_snapshot();
        a.dirty_pages = vec![(3, vec![0xCC]), (1, vec![0xAA, 0xBB])];
        let mut b = sample_snapshot();
        b.dirty_pages = vec![(1, vec![0xAA, 0xBB]), (3, vec![0xCC])];
        assert_eq!(a.encode(), b.encode());
    }

    #[test]
    fn t14_2_single_bit_corruption_is_rejected() {
        let bytes = sample_snapshot().encode();

        // Flip one bit inside the payload (past the header, before the CRC).
        for &index in &[HEADER_LEN + 3, HEADER_LEN + 16, 40, bytes.len() - 8] {
            let mut corrupted = bytes.clone();
            corrupted[index] ^= 0b0000_0001;
            assert_eq!(
                BrainSnapshot::decode(&corrupted),
                Err(SnapshotError::ChecksumMismatch),
                "bit flip at byte {index} must be caught by crc32"
            );
        }

        // Truncation must also be rejected (never silently accepted).
        let truncated = &bytes[..bytes.len() - 1];
        assert!(matches!(
            BrainSnapshot::decode(truncated),
            Err(SnapshotError::ChecksumMismatch) | Err(SnapshotError::TruncatedPayload)
        ));

        // Wrong magic / version are reported distinctly.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            BrainSnapshot::decode(&bad_magic),
            Err(SnapshotError::InvalidMagic)
        );

        let mut bad_version = bytes.clone();
        bad_version[8..12].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(
            BrainSnapshot::decode(&bad_version),
            Err(SnapshotError::UnsupportedVersion)
        );
    }

    #[test]
    fn t14_3_hot_swap_lora_keeps_base_weights_isolated() {
        let snapshot = sample_snapshot();
        let base = snapshot.base_weights.clone();
        let lora = snapshot.loras[0].clone();

        let adapted = apply_lora_view(&base, &lora).expect("shape matches");

        // Base weights are untouched (proved by value and by borrow rules).
        assert_eq!(base, snapshot.base_weights);
        assert_eq!(snapshot.base_weights.len(), 6);
        assert_eq!(adapted.len(), lora.rows * lora.cols);

        // adapted == base + (alpha / rank) * B * A
        let delta = lora.delta();
        assert_eq!(delta.len(), adapted.len());
        for (index, value) in adapted.iter().enumerate() {
            let expected = base[index] + delta[index];
            assert!(
                (value - expected).abs() <= f32::EPSILON * 8.0,
                "row {index}: {value} != {expected}"
            );
            assert!(delta[index].is_finite());
        }

        // Swapping in another adapter leaves the base untouched as well.
        let other = LoraAdapter::new(
            "docs-v1",
            1,
            2,
            3,
            2.0,
            vec![1.0, 0.0, -1.0],
            vec![0.5, 0.5],
        );
        let adapted_other = apply_lora_view(&base, &other).expect("shape matches");
        assert_eq!(base, snapshot.base_weights);
        assert_ne!(adapted, adapted_other);

        // A mismatched shape is an error, not a silent corruption.
        let bad = LoraAdapter::new("bad", 2, 4, 4, 1.0, vec![0.0; 8], vec![0.0; 8]);
        assert!(apply_lora_view(&base, &bad).is_err());
    }

    #[test]
    fn t14_5_incremental_dirty_page_checkpoint() {
        let mut snapshot = sample_snapshot();
        assert_eq!(
            snapshot.dirty_pages,
            vec![(1, vec![0xAA, 0xBB]), (3, vec![0xCC])]
        );

        snapshot.apply_dirty_checkpoint(vec![(7, vec![0x11, 0x22, 0x33])]);
        assert_eq!(
            snapshot.dirty_pages,
            vec![
                (1, vec![0xAA, 0xBB]),
                (3, vec![0xCC]),
                (7, vec![0x11, 0x22, 0x33])
            ]
        );
        assert_eq!(snapshot.dirty_bytes(), 6);

        // Re-writing an existing page replaces it, no duplicate ids.
        snapshot.apply_dirty_checkpoint(vec![(1, vec![0xFF]), (9, vec![])]);
        assert_eq!(
            snapshot.dirty_pages,
            vec![
                (1, vec![0xFF]),
                (3, vec![0xCC]),
                (7, vec![0x11, 0x22, 0x33]),
                (9, vec![])
            ]
        );
        assert_eq!(snapshot.dirty_bytes(), 5);

        // Checkpointed state survives a round-trip bit-exactly.
        let bytes = snapshot.encode();
        assert_eq!(BrainSnapshot::decode(&bytes).expect("valid"), snapshot);

        // An empty checkpoint is a no-op.
        let before = snapshot.clone();
        snapshot.apply_dirty_checkpoint(Vec::new());
        assert_eq!(snapshot, before);
    }

    #[test]
    fn t14_5b_save_and_load_round_trip() {
        let snapshot = sample_snapshot();
        let dir = std::env::temp_dir().join(format!(
            "vveslin-snapshot-test-{}-{}",
            std::process::id(),
            snapshot.tick
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("brain.vveslin");

        snapshot.save_to_path(&path).expect("save");
        let loaded = BrainSnapshot::load_from_path(&path).expect("load");
        assert_eq!(loaded, snapshot);
        assert_eq!(loaded.encode(), snapshot.encode());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir_all(&dir);

        // Missing files surface as Io errors, never as panics.
        let missing = dir.join("nope.vveslin");
        assert!(matches!(
            BrainSnapshot::load_from_path(&missing),
            Err(SnapshotError::Io(_))
        ));
    }
}
