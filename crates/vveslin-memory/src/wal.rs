//! Write-ahead log backed by a memory-mapped file.
//!
//! This module is **100% safe Rust** (`#![forbid(unsafe_code)]` applies here).
//! Every byte-level operation goes through [`vveslin_os_sys::RawMmap`], which
//! owns the actual `unsafe` mapping boundary.
//!
//! # On-disk layout
//!
//! ```text
//! header (28 bytes total; the first 24 are covered by `hdr_crc`)
//!   [ 0.. 8)  magic        = b"VVWAL000"
//!   [ 8..16)  write_offset = u64 LE   end of the last committed record
//!   [16..24)  seq          = u64 LE   next sequence number to assign
//!   [24..28)  hdr_crc      = u32 LE   crc32 over bytes [0..24)
//!
//! record (16-byte header + payload)
//!   [ 0.. 4)  len          = u32 LE   payload length
//!   [ 4..12)  seq          = u64 LE
//!   [12..16)  crc          = u32 LE   crc32 over the payload
//!   [16..  )  payload
//! ```
//!
//! A record is only durable once the header's `write_offset` covers it, so a
//! crash in the middle of [`WalMmapStore::append`] leaves at most a torn tail
//! that [`WalMmapStore::recover_valid_records`] simply ignores.

#![forbid(unsafe_code)]

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use vveslin_os_sys::RawMmap;

/// File magic for the WAL container.
pub const MAGIC: [u8; 8] = *b"VVWAL000";

/// Number of leading header bytes covered by `hdr_crc`
/// (`magic` + `write_offset` + `seq`).
pub const HEADER_CRC_SPAN: usize = 24;

/// Total header size: the 24 CRC-covered bytes plus the 4-byte `hdr_crc`.
pub const HEADER_LEN: usize = 28;

/// Fixed-size record header: `len` + `seq` + `crc`.
pub const RECORD_HEADER_LEN: usize = 16;

/// Hard upper bound on a single record payload (sanity bound against corrupt
/// length fields). 64 MiB.
pub const MAX_RECORD_LEN: usize = 64 * 1024 * 1024;

// ---------------------------------------------------------------------------
// CRC32 (IEEE 802.3, reflected polynomial 0xEDB8_8320)
// ---------------------------------------------------------------------------

/// Standard CRC-32 (the one used by zip/png/ethernet).
///
/// Implemented bitwise so there is no table, no allocation, and no external
/// crate. `crc32(b"123456789") == 0xCBF4_3926`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            // Branch-free: `mask` is all-ones when the low bit is set.
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Everything that can go wrong in this module.
#[derive(Debug)]
pub enum MemoryError {
    /// Underlying mapping / filesystem failure.
    Io(io::Error),
    /// The append would not fit in the mapped region.
    CapacityExceeded {
        /// Bytes required for the record plus the current write offset.
        needed: usize,
        /// Usable capacity of the mapping.
        capacity: usize,
    },
    /// A record's length field exceeds [`MAX_RECORD_LEN`].
    RecordTooLarge {
        /// The offending length.
        len: usize,
        /// The configured ceiling.
        max: usize,
    },
    /// The header magic or its checksum did not validate.
    CorruptHeader(&'static str),
    /// A vector element was `NaN` or infinite.
    NotFinite {
        /// Index of the first offending element.
        index: usize,
    },
    /// The vector's L2 norm exceeded the gate's limit.
    NormExceeded {
        /// Observed norm.
        norm: f64,
        /// Configured maximum.
        max: f64,
    },
    /// The gate itself was constructed with a nonsensical limit.
    InvalidInvariant(String),
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryError::Io(e) => write!(f, "wal io error: {e}"),
            MemoryError::CapacityExceeded { needed, capacity } => write!(
                f,
                "wal capacity exceeded: need {needed} bytes, mapping holds {capacity}"
            ),
            MemoryError::RecordTooLarge { len, max } => {
                write!(f, "wal record too large: {len} bytes (max {max})")
            }
            MemoryError::CorruptHeader(why) => write!(f, "wal header corrupt: {why}"),
            MemoryError::NotFinite { index } => {
                write!(
                    f,
                    "vector invariant violated: element {index} is NaN or infinite"
                )
            }
            MemoryError::NormExceeded { norm, max } => {
                write!(
                    f,
                    "vector invariant violated: norm {norm} exceeds max {max}"
                )
            }
            MemoryError::InvalidInvariant(why) => {
                write!(f, "invalid invariant configuration: {why}")
            }
        }
    }
}

impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MemoryError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for MemoryError {
    fn from(e: io::Error) -> Self {
        MemoryError::Io(e)
    }
}

// ---------------------------------------------------------------------------
// Little-endian helpers (safe, bounds-checked by the caller's slicing)
// ---------------------------------------------------------------------------

fn read_u32(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

fn read_u64(buf: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&buf[at..at + 8]);
    u64::from_le_bytes(raw)
}

// ---------------------------------------------------------------------------
// WAL store
// ---------------------------------------------------------------------------

/// Append-only, crash-tolerable log over a memory-mapped file.
///
/// Every record is written before the header's `write_offset` is advanced and
/// flushed, which makes recovery a simple prefix scan.
pub struct WalMmapStore {
    path: PathBuf,
    mmap: RawMmap,
    capacity: usize,
    write_offset: u64,
    next_seq: u64,
}

impl WalMmapStore {
    /// Opens (creating or reusing) the WAL at `path` with a mapping of
    /// `capacity_bytes`.
    ///
    /// If the file already holds a valid header, the previous `write_offset`
    /// and sequence counter are resumed; otherwise the header is (re)written.
    pub fn open(path: impl AsRef<Path>, capacity_bytes: usize) -> Result<Self, MemoryError> {
        let path = path.as_ref().to_path_buf();
        let mmap = RawMmap::open_rw(&path, capacity_bytes).map_err(MemoryError::Io)?;
        let capacity = mmap.as_slice().len();

        if capacity <= HEADER_LEN {
            return Err(MemoryError::CapacityExceeded {
                needed: HEADER_LEN + RECORD_HEADER_LEN + 1,
                capacity,
            });
        }

        let mut store = WalMmapStore {
            path,
            mmap,
            capacity,
            write_offset: HEADER_LEN as u64,
            next_seq: 0,
        };
        store.load_or_init_header()?;
        Ok(store)
    }

    /// Path this WAL is mapped from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Usable bytes in the mapping.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Offset at which the next record will be written.
    pub fn write_offset(&self) -> u64 {
        self.write_offset
    }

    /// Sequence number the next [`WalMmapStore::append`] will use.
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Number of records currently accepted by a recovery scan.
    pub fn record_count(&self) -> usize {
        self.recover_valid_records().len()
    }

    /// Appends `payload`, returning the sequence number assigned to it.
    ///
    /// Order of operations matters for crash safety:
    /// 1. write `len`/`seq`/`crc`/payload at `write_offset`
    /// 2. advance and persist the header
    /// 3. flush
    ///
    /// A crash between (1) and (2) leaves bytes past `write_offset` that no
    /// recovering reader will ever trust.
    pub fn append(&mut self, payload: &[u8]) -> Result<u64, MemoryError> {
        if payload.len() > MAX_RECORD_LEN {
            return Err(MemoryError::RecordTooLarge {
                len: payload.len(),
                max: MAX_RECORD_LEN,
            });
        }

        let needed = RECORD_HEADER_LEN + payload.len();
        let start = self.write_offset as usize;
        let end = start.saturating_add(needed);
        if end > self.capacity {
            return Err(MemoryError::CapacityExceeded {
                needed: end,
                capacity: self.capacity,
            });
        }

        let seq = self.next_seq;
        let crc = crc32(payload);

        {
            let record = &mut self.mmap.as_mut_slice()[start..end];
            record[0..4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            record[4..12].copy_from_slice(&seq.to_le_bytes());
            record[12..16].copy_from_slice(&crc.to_le_bytes());
            record[RECORD_HEADER_LEN..].copy_from_slice(payload);
        }

        self.write_offset = end as u64;
        self.next_seq = seq.wrapping_add(1);
        self.persist_header()?;
        self.flush()?;
        Ok(seq)
    }

    /// Flushes the mapping to stable storage.
    pub fn flush(&self) -> Result<(), MemoryError> {
        self.mmap.flush().map_err(MemoryError::Io)
    }

    /// Replays the log, returning `(seq, payload)` for every intact record.
    ///
    /// Scanning stops cleanly at the first anomaly — partial record, bad
    /// length, CRC mismatch, or non-monotonic sequence — so a torn tail from
    /// a simulated (or real) crash is silently discarded.
    pub fn recover_valid_records(&self) -> Vec<(u64, Vec<u8>)> {
        let mut records = Vec::new();
        let bytes = self.mmap.as_slice();

        if bytes.len() < HEADER_LEN || bytes[..8] != MAGIC {
            return records;
        }
        if crc32(&bytes[..HEADER_CRC_SPAN]) != read_u32(bytes, HEADER_CRC_SPAN) {
            return records;
        }

        let limit = (read_u64(bytes, 8) as usize).min(bytes.len());
        let mut cursor = HEADER_LEN;
        let mut last_seq: Option<u64> = None;

        while cursor + RECORD_HEADER_LEN <= limit {
            let len = read_u32(bytes, cursor) as usize;
            if len > MAX_RECORD_LEN {
                break;
            }
            let seq = read_u64(bytes, cursor + 4);
            let crc = read_u32(bytes, cursor + 12);

            let payload_start = cursor + RECORD_HEADER_LEN;
            let payload_end = match payload_start.checked_add(len) {
                Some(end) => end,
                None => break,
            };
            if payload_end > limit {
                // Partial tail: the record was started but never committed.
                break;
            }

            let payload = &bytes[payload_start..payload_end];
            if crc32(payload) != crc {
                break;
            }
            if let Some(previous) = last_seq
                && seq <= previous
            {
                break;
            }

            records.push((seq, payload.to_vec()));
            last_seq = Some(seq);
            cursor = payload_end;
        }

        records
    }

    // -- internals ---------------------------------------------------------

    fn load_or_init_header(&mut self) -> Result<(), MemoryError> {
        let mut header = [0u8; HEADER_LEN];
        header.copy_from_slice(&self.mmap.as_slice()[..HEADER_LEN]);

        let magic_ok = header[..8] == MAGIC;
        let crc_ok = crc32(&header[..HEADER_CRC_SPAN]) == read_u32(&header, HEADER_CRC_SPAN);

        if magic_ok && crc_ok {
            let offset = read_u64(&header, 8);
            let seq = read_u64(&header, 16);
            if offset >= HEADER_LEN as u64 && offset as usize <= self.capacity {
                self.write_offset = offset;
                self.next_seq = seq;
                return Ok(());
            }
        }

        // Fresh file, or a header we cannot trust: start over from zero.
        self.write_offset = HEADER_LEN as u64;
        self.next_seq = 0;
        self.persist_header()?;
        self.flush()?;
        Ok(())
    }

    fn persist_header(&mut self) -> Result<(), MemoryError> {
        let mut header = [0u8; HEADER_LEN];
        header[..8].copy_from_slice(&MAGIC);
        header[8..16].copy_from_slice(&self.write_offset.to_le_bytes());
        header[16..24].copy_from_slice(&self.next_seq.to_le_bytes());
        let crc = crc32(&header[..HEADER_CRC_SPAN]);
        header[HEADER_CRC_SPAN..HEADER_LEN].copy_from_slice(&crc.to_le_bytes());

        self.mmap.as_mut_slice()[..HEADER_LEN].copy_from_slice(&header);
        Ok(())
    }
}

impl fmt::Debug for WalMmapStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WalMmapStore")
            .field("path", &self.path)
            .field("capacity", &self.capacity)
            .field("write_offset", &self.write_offset)
            .field("next_seq", &self.next_seq)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Invariant gate
// ---------------------------------------------------------------------------

/// Cheap pre-flight validation for embeddings before they enter memory.
///
/// Rejects non-finite components and vectors whose L2 norm is too large, which
/// is the classic pair of preconditions for avoiding NaN drift and runaway
/// attention weights downstream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InvariantGate {
    /// Largest permitted L2 norm.
    pub max_norm: f32,
}

impl InvariantGate {
    /// Creates a gate with the given maximum L2 norm.
    ///
    /// `max_norm` may be `f32::INFINITY` to only reject non-finite values.
    pub const fn new(max_norm: f32) -> Self {
        InvariantGate { max_norm }
    }

    /// The configured maximum L2 norm.
    pub const fn max_norm(&self) -> f32 {
        self.max_norm
    }

    /// Validates `v`, returning `Ok(())` only if every component is finite and
    /// `||v||_2 <= max_norm`.
    pub fn check_vector(&self, v: &[f32]) -> Result<(), MemoryError> {
        if self.max_norm.is_nan() {
            return Err(MemoryError::InvalidInvariant(
                "max_norm must not be NaN".to_string(),
            ));
        }

        // Accumulate in f64 so long vectors cannot overflow to infinity
        // mid-sum and produce a false positive.
        let mut sum_sq: f64 = 0.0;
        for (index, &x) in v.iter().enumerate() {
            if !x.is_finite() {
                return Err(MemoryError::NotFinite { index });
            }
            let x = f64::from(x);
            sum_sq += x * x;
        }

        let norm = sum_sq.sqrt();
        let max = f64::from(self.max_norm);
        if norm > max {
            return Err(MemoryError::NormExceeded { norm, max });
        }
        Ok(())
    }

    /// Convenience: validates every vector, reporting the first failure.
    pub fn check_batch<'a, I>(&self, vectors: I) -> Result<(), MemoryError>
    where
        I: IntoIterator<Item = &'a [f32]>,
    {
        for v in vectors {
            self.check_vector(v)?;
        }
        Ok(())
    }
}

impl Default for InvariantGate {
    fn default() -> Self {
        InvariantGate {
            max_norm: f32::INFINITY,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut path = std::env::temp_dir();
        path.push(format!(
            "vveslin-wal-{}-{}-{}.wal",
            tag,
            std::process::id(),
            nanos
        ));
        path
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn gate_rejects_non_finite_and_oversized() {
        let gate = InvariantGate::new(10.0);
        assert!(gate.check_vector(&[3.0, 4.0]).is_ok());
        assert!(matches!(
            gate.check_vector(&[f32::NAN]),
            Err(MemoryError::NotFinite { index: 0 })
        ));
        assert!(matches!(
            gate.check_vector(&[f32::INFINITY]),
            Err(MemoryError::NotFinite { index: 0 })
        ));
        assert!(matches!(
            gate.check_vector(&[10.0, 10.0]),
            Err(MemoryError::NormExceeded { .. })
        ));
    }

    #[test]
    fn append_and_recover_roundtrip() {
        let path = temp_path("roundtrip");
        {
            let mut wal = WalMmapStore::open(&path, 4096).expect("open");
            assert_eq!(wal.append(b"alpha").unwrap(), 0);
            assert_eq!(wal.append(b"beta").unwrap(), 1);
            assert_eq!(wal.append(b"gamma").unwrap(), 2);

            let records = wal.recover_valid_records();
            assert_eq!(records.len(), 3);
            assert_eq!(records[0], (0, b"alpha".to_vec()));
            assert_eq!(records[2], (2, b"gamma".to_vec()));
        }
        // Reopening resumes the previous state.
        {
            let mut wal = WalMmapStore::open(&path, 4096).expect("reopen");
            assert_eq!(wal.next_seq(), 3);
            assert_eq!(wal.recover_valid_records().len(), 3);
            assert_eq!(wal.append(b"delta").unwrap(), 3);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ignores_torn_tail_after_simulated_crash() {
        let path = temp_path("torn");
        {
            let mut wal = WalMmapStore::open(&path, 4096).expect("open");
            wal.append(b"aa").unwrap();
            wal.append(b"bb").unwrap();
            wal.append(b"cc").unwrap();
        }
        // Flip a byte inside the final record's payload, as if the tail had
        // been half-written when the process died.
        {
            let mut mmap = RawMmap::open_rw(&path, 4096).expect("reopen raw");
            let last_payload = HEADER_LEN + (RECORD_HEADER_LEN + 2) * 2 + RECORD_HEADER_LEN;
            let slice = mmap.as_mut_slice();
            slice[last_payload] ^= 0xFF;
            mmap.flush().unwrap();
        }
        let wal = WalMmapStore::open(&path, 4096).expect("reopen");
        let records = wal.recover_valid_records();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1], (1, b"bb".to_vec()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn capacity_is_enforced() {
        let path = temp_path("capacity");
        let mut wal = WalMmapStore::open(&path, 96).expect("open");
        let payload = [0u8; 32];
        assert!(wal.append(&payload).is_ok());
        assert!(matches!(
            wal.append(&payload),
            Err(MemoryError::CapacityExceeded { .. })
        ));
        let _ = std::fs::remove_file(&path);
    }
}
