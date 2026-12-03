#![forbid(unsafe_code)]

//! T14 — `.vveslin` snapshot format, canonical cross-platform layout, and
//! hot-swap LoRA isolation.
//!
//! `vveslin-snapshot` is treated as a black box here: bytes in, bytes out. A
//! snapshot written on Windows 11 must be byte-identical to one written on
//! Linux, single-bit corruption must never be accepted, and swapping a LoRA
//! adapter must never touch the consolidated base weights.

use vveslin_snapshot::{
    BrainSnapshot, FORMAT_VERSION, LoraAdapter, MAGIC, SnapshotError, apply_lora_view,
};

/// Header layout: `magic(8) | version(4) | tick(8) | epoch(8)`, all LE.
const VERSION_OFF: usize = MAGIC.len();
const TICK_OFF: usize = VERSION_OFF + 4;
const EPOCH_OFF: usize = TICK_OFF + 8;
const CHECKSUM_LEN: usize = 4;

fn lora(name: &str, rows: usize, cols: usize, rank: usize, seed: f32) -> LoraAdapter {
    let a = (0..rank * cols).map(|i| seed + i as f32 * 0.25).collect();
    let b = (0..rows * rank).map(|i| seed - i as f32 * 0.5).collect();
    LoraAdapter::new(name, rank, rows, cols, 2.0, a, b)
}

fn sample() -> BrainSnapshot {
    let mut snap = BrainSnapshot::new(0xDEAD_BEEF_0000_0001, 7);
    snap.base_weights = vec![0.5, -1.25, 3.0, 0.0];
    snap.fast_weights = vec![1.0, 2.0, 3.0];
    snap.dirty_pages = vec![(2, vec![0xAA, 0xBB]), (9, vec![0xEE])];
    snap.loras = vec![lora("code-review-v3", 2, 2, 2, 0.5)];
    snap
}

/// The only three rejections a tampered `.vveslin` file may produce.
fn rejected(result: Result<BrainSnapshot, SnapshotError>) -> bool {
    matches!(
        result,
        Err(SnapshotError::InvalidMagic)
            | Err(SnapshotError::ChecksumMismatch)
            | Err(SnapshotError::UnsupportedVersion)
    )
}

#[test]
fn t14_1_vveslin_bit_exact_roundtrip() {
    let original = sample();
    let bytes = original.encode();

    assert_eq!(&bytes[..MAGIC.len()], MAGIC);
    assert_eq!(&bytes[VERSION_OFF..TICK_OFF], &FORMAT_VERSION.to_le_bytes());

    let decoded = BrainSnapshot::decode(&bytes).expect("valid snapshot must decode");
    assert_eq!(
        decoded, original,
        "decoded snapshot must equal the original"
    );
    assert_eq!(
        bytes,
        decoded.encode(),
        "re-encoding must be bit-exact (canonical form)"
    );
}

#[test]
fn t14_2_single_bit_corruption_rejected() {
    let bytes = sample().encode();

    let sections: [(&str, usize); 3] = [
        ("header/magic", 0),
        ("body", TICK_OFF + 1),
        ("checksum", bytes.len() - CHECKSUM_LEN),
    ];

    for (label, offset) in sections {
        for bit in 0..8u8 {
            let mut corrupted = bytes.clone();
            corrupted[offset] ^= 1u8 << bit;
            assert!(
                rejected(BrainSnapshot::decode(&corrupted)),
                "bit {bit} flip in {label} (byte {offset}) must be rejected"
            );
        }
    }

    // Version bits are reported distinctly, never folded into the payload.
    let mut bad_version = bytes.clone();
    bad_version[VERSION_OFF] ^= 0b0000_0001;
    assert_eq!(
        BrainSnapshot::decode(&bad_version),
        Err(SnapshotError::UnsupportedVersion)
    );

    // Truncation must never be silently accepted.
    assert!(BrainSnapshot::decode(&bytes[..bytes.len() - 1]).is_err());
}

#[test]
fn t14_3_hot_swap_lora_base_weight_isolation() {
    let mut snapshot = sample();
    let base_bits: Vec<u32> = snapshot.base_weights.iter().map(|w| w.to_bits()).collect();

    snapshot.loras = vec![lora("adapter-a", 2, 2, 1, 0.25)];
    let view_a = apply_lora_view(&snapshot.base_weights, &snapshot.loras[0]).expect("A fits");

    // Hot swap: replace the adapter only; the base weights stay put.
    snapshot.loras = vec![lora("adapter-b", 2, 2, 2, 0.75)];
    let view_b = apply_lora_view(&snapshot.base_weights, &snapshot.loras[0]).expect("B fits");

    assert_ne!(
        view_a, view_b,
        "different adapters must yield different views"
    );
    assert_ne!(
        view_b, snapshot.base_weights,
        "the adapter must actually contribute a delta"
    );
    assert_eq!(view_b.len(), snapshot.base_weights.len());

    let after_bits: Vec<u32> = snapshot.base_weights.iter().map(|w| w.to_bits()).collect();
    assert_eq!(
        base_bits, after_bits,
        "base weights must be bit-for-bit unchanged across a LoRA swap"
    );

    // A shape-mismatched adapter is refused, not silently truncated.
    let bad = LoraAdapter::new("bad", 2, 3, 3, 1.0, vec![0.0], vec![0.0, 0.0]);
    assert!(apply_lora_view(&snapshot.base_weights, &bad).is_err());
}

#[test]
fn t14_4_cross_platform_canonical_le_layout() {
    assert_eq!(MAGIC, b"VVESLIN0", "magic is fixed ASCII");
    assert_eq!(*MAGIC, *b"VVESLIN0");
    assert_eq!(FORMAT_VERSION, 0, "v0.0.0 format version");

    let bytes = sample().encode();

    // Every numeric header field is little-endian, so Win11 == Linux byte-wise.
    assert_eq!(&bytes[..VERSION_OFF], MAGIC.as_slice());
    assert_eq!(&bytes[VERSION_OFF..TICK_OFF], &0u32.to_le_bytes());
    assert_eq!(
        &bytes[TICK_OFF..EPOCH_OFF],
        &0xDEAD_BEEF_0000_0001u64.to_le_bytes()
    );
    assert_eq!(&bytes[EPOCH_OFF..EPOCH_OFF + 8], &7u64.to_le_bytes());
    assert_eq!(
        &bytes[EPOCH_OFF + 8..EPOCH_OFF + 12],
        &4u32.to_le_bytes(),
        "base_weights length is a LE u32"
    );

    // The checksum is over every preceding byte and is itself LE.
    let (body, crc_bytes) = bytes.split_at(bytes.len() - CHECKSUM_LEN);
    let mut crc = [0u8; 4];
    crc.copy_from_slice(crc_bytes);
    assert_eq!(crc, vveslin_memory::crc32(body).to_le_bytes());

    // Determinism: two encodes of the same logical snapshot agree exactly.
    assert_eq!(bytes, sample().encode());
}

#[test]
fn t14_5_incremental_dirty_page_checkpoint() {
    let mut snapshot = BrainSnapshot::new(11, 3);
    snapshot.apply_dirty_checkpoint(vec![(2, vec![0x02]), (1, vec![0x01])]);
    assert_eq!(snapshot.dirty_pages, vec![(1, vec![0x01]), (2, vec![0x02])]);
    assert_eq!(snapshot.dirty_bytes(), 2);

    // Update the existing page 2 and insert the new page 5.
    snapshot.apply_dirty_checkpoint(vec![(5, vec![0x05]), (2, vec![0x22, 0x22])]);
    assert_eq!(
        snapshot.dirty_pages,
        vec![(1, vec![0x01]), (2, vec![0x22, 0x22]), (5, vec![0x05])],
        "existing pages are replaced in place, new pages appended in id order"
    );
    assert_eq!(snapshot.dirty_bytes(), 4);

    // Re-applying the same checkpoint is idempotent and keeps encoding canonical.
    let first = snapshot.encode();
    snapshot.apply_dirty_checkpoint(vec![(5, vec![0x05]), (2, vec![0x22, 0x22])]);
    assert_eq!(snapshot.dirty_pages.len(), 3);
    assert_eq!(
        snapshot.encode(),
        first,
        "checkpoint application must be idempotent"
    );

    // The checkpointed snapshot survives the wire format unchanged.
    let decoded = BrainSnapshot::decode(&first).expect("checkpoint snapshot decodes");
    assert_eq!(decoded, snapshot);
}
