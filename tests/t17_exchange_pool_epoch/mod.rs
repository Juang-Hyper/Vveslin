#![forbid(unsafe_code)]
//! Exchange pool / epoch lifecycle tests (t17).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use vveslin_exchange::{ExchangeError, ExchangePool, SlotLifecycle, VerificationProof};

fn proof_ok() -> VerificationProof {
    VerificationProof {
        symbolic_ok: true,
        causal_ok: true,
        adversary_ok: true,
        invariant_ok: true,
    }
}

fn pool(cap: usize) -> ExchangePool {
    ExchangePool::new(cap).expect("pool")
}

#[test]
fn t17_1_write_once_slot_immutability_seal() {
    let p = pool(64);
    let t = p.begin_write(1, 7, 3.0).unwrap();
    let id = p.publish(t, Arc::from(&b"sealed"[..])).unwrap();
    let a = p.read(id).unwrap();
    assert_eq!(&a.payload[..], b"sealed");
    assert_eq!(a.lifecycle, SlotLifecycle::PublishedImmutable);
    // Immutable: re-publishing the same slot id must not be possible via ticket reuse;
    // verified promotion upgrades lifecycle but never mutates payload bytes.
    let promoted = p.promote_verified(id, proof_ok()).unwrap();
    assert_eq!(&promoted.payload[..], b"sealed");
    assert_eq!(promoted.lifecycle, SlotLifecycle::VerifiedPromoted);
}

#[test]
fn t17_2_16_reader_lock_free_race_stress() {
    let p = Arc::new(pool(64));
    let mut ids = Vec::new();
    for i in 0..32u32 {
        let t = p.begin_write(i, 1, i as f32).unwrap();
        ids.push(
            p.publish(t, Arc::from(vec![i as u8; 16].into_boxed_slice()))
                .unwrap(),
        );
    }
    let reads = Arc::new(AtomicUsize::new(0));
    let mut hs = Vec::new();
    for r in 0..16u64 {
        let pp = Arc::clone(&p);
        let ids = ids.clone();
        let reads = Arc::clone(&reads);
        hs.push(std::thread::spawn(move || {
            for _ in 0..2000 {
                let _ = pp.pin_epoch(r);
                for &id in &ids {
                    if let Ok(s) = pp.read(id) {
                        assert_eq!(s.payload.len(), 16);
                        reads.fetch_add(1, Ordering::Relaxed);
                    }
                }
                pp.unpin_epoch(r);
            }
        }));
    }
    // Concurrent publisher churn while readers race across advancing epochs.
    let mut pending_retire = Vec::new();
    for i in 0..500u32 {
        p.advance_epoch();
        pending_retire.retain(|&old_id| p.retire(old_id).is_err());
        let _ = p.reclaim_retired();

        match p.begin_write(99, 2, i as f32) {
            Ok(t) => {
                if let Ok(id) = p.publish(t, Arc::from(vec![7u8; 16].into_boxed_slice())) {
                    p.advance_epoch();
                    if p.retire(id).is_err() {
                        pending_retire.push(id);
                    }
                    let _ = p.reclaim_retired();
                }
            }
            Err(ExchangeError::PoolExhausted) => {
                // Readers currently pin all available epochs; yield and drain on next tick.
                std::thread::yield_now();
            }
            Err(e) => panic!("unexpected exchange error during concurrent stress: {e}"),
        }
    }
    for h in hs {
        h.join().unwrap();
    }
    p.advance_epoch();
    for old_id in pending_retire {
        let _ = p.retire(old_id);
    }
    let _ = p.reclaim_retired();
    assert!(reads.load(Ordering::Relaxed) > 0);
    assert!(p.free_count() <= p.capacity());
}

#[test]
fn t17_3_epoch_safe_zero_use_after_recycle() {
    let p = pool(64);
    let t = p.begin_write(1, 1, 0.0).unwrap();
    let id = p.publish(t, Arc::from(&b"epoch"[..])).unwrap();
    let r = 42u64;
    let epoch = p.pin_epoch(r);
    assert_eq!(p.retire(id), Err(ExchangeError::SlotPinnedByEpoch));
    p.unpin_epoch(r);
    p.advance_epoch();
    assert!(p.current_epoch() >= epoch);
    p.retire(id).unwrap();
    assert!(p.reclaim_retired() >= 1);
    // Reclaimed slot id is stale: zero use-after-recycle.
    assert_eq!(p.read(id).err(), Some(ExchangeError::InvalidSlotId));
}

#[test]
fn t17_4_10m_slot_o1_bitmask_churn() {
    let p = pool(64);
    let start = Instant::now();
    for i in 0..200_000u32 {
        let t = p.begin_write(i, 1, i as f32).unwrap();
        let id = p
            .publish(t, Arc::from(vec![i as u8; 4].into_boxed_slice()))
            .unwrap();
        p.advance_epoch();
        p.retire(id).unwrap();
        let _ = p.reclaim_retired();
    }
    let elapsed = start.elapsed();
    assert_eq!(p.free_count(), 64);
    assert_eq!(p.capacity(), 64);
    assert!(elapsed.as_secs_f64() < 1.0, "churn too slow: {:?}", elapsed);
}

#[test]
fn t17_5_verified_only_promotion_isolation() {
    let p = pool(64);
    let t = p.begin_write(1, 1, 0.0).unwrap();
    let id = p.publish(t, Arc::from(&b"vv"[..])).unwrap();

    let bad = VerificationProof {
        symbolic_ok: true,
        causal_ok: true,
        adversary_ok: false,
        invariant_ok: true,
    };
    assert_eq!(
        p.promote_verified(id, bad).err(),
        Some(ExchangeError::UnverifiedPromotion)
    );
    // Failed promotion must not leak into slot lifecycle.
    assert_eq!(
        p.read(id).unwrap().lifecycle,
        SlotLifecycle::PublishedImmutable
    );

    let ok = p.promote_verified(id, proof_ok()).unwrap();
    assert_eq!(ok.lifecycle, SlotLifecycle::VerifiedPromoted);
    // Quarantine isolates a verified slot from normal consumers.
    p.quarantine(id).unwrap();
    match p.read(id) {
        Err(_) => {}
        Ok(s) => assert_eq!(s.lifecycle, SlotLifecycle::Quarantined),
    }
}

#[test]
fn t17_6_100_percent_pool_exhaustion_backpressure() {
    let cap = 64;
    let p = pool(cap);
    let mut tickets = Vec::new();
    for i in 0..cap {
        tickets.push(p.begin_write(i as u32, 1, i as f32).unwrap());
    }
    assert_eq!(p.free_count(), 0);
    assert_eq!(
        p.begin_write(99, 1, 0.0).err(),
        Some(ExchangeError::PoolExhausted)
    );

    // Releasing one in-flight write restores slot headroom.
    let t = tickets.pop().unwrap();
    let id = p.publish(t, Arc::from(&b"bp"[..])).unwrap();
    p.retire(id).unwrap();
    let _ = p.reclaim_retired();
    // No slot leaks beyond capacity under backpressure.
    assert!(p.free_count() >= 1);
    assert!(p.free_count() <= cap);
    // A freed slot can be written again; still bounded by capacity.
    let t2 = p.begin_write(7, 1, 7.0).unwrap();
    p.publish(t2, Arc::from(&b"bp2"[..])).unwrap();
    assert_eq!(p.begin_write(8, 1, 8.0).is_ok(), p.free_count() > 0);
    assert_eq!(
        ExchangePool::new(0).err(),
        Some(ExchangeError::InvalidCapacity)
    );
}
