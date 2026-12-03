#![forbid(unsafe_code)]

//! T02 — cache / paged allocator invariants, no-flusher static audit.
//!
//! These tests exercise the *public* `vveslin_cache` surface only:
//! `CentralSurpriseCache`, `LocalLobeCache` and `PagedAllocator`.

use std::path::{Path, PathBuf};

use vveslin_cache::{CentralSurpriseCache, LocalLobeCache, PAGE_SIZE, PagedAllocator};

// ---------------------------------------------------------------------------
// t2_1 — exact victim selection
// ---------------------------------------------------------------------------

#[test]
fn t2_1_soa_simd_eviction_exactness() {
    let mut cache =
        CentralSurpriseCache::new(4, 1.0, 4.0, 0.00005).expect("construct central cache");

    let tick: u64 = 10;
    let entries: [(u64, &[u8], f32); 4] = [
        (101, b"aa", 0.5),
        (102, b"bb", 1.5),
        (103, b"cc", 3.0),
        (104, b"dd", 8.0),
    ];

    for (key, data, surprise) in entries {
        let evicted = cache
            .insert_or_update(key, data, surprise, tick)
            .expect("insert while filling capacity");
        assert!(
            evicted.is_none(),
            "no eviction may happen while there is still free capacity"
        );
    }

    // Snapshot the exact retention scores and locate the strict minimum.
    let mut scored: Vec<(u64, f32)> = entries
        .iter()
        .map(|(key, _, _)| {
            (
                *key,
                cache
                    .retention_score(*key, tick)
                    .expect("resident key must expose a retention score"),
            )
        })
        .collect();
    scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));

    let (victim, victim_score) = scored[0];
    for (key, score) in scored.iter().skip(1) {
        assert!(
            *score > victim_score,
            "retention tie between {key} and {victim} would make the victim ambiguous"
        );
    }

    // One more insert forces exactly one eviction.
    let evicted = cache
        .insert_or_update(999, b"new", 2.0, tick)
        .expect("insert beyond capacity");

    assert!(
        !cache.contains(victim),
        "the lowest-retention victim {victim} must be the one evicted"
    );

    if let Some(evicted_key) = evicted {
        assert_eq!(
            evicted_key, victim,
            "insert_or_update must report the exact evicted key"
        );
    }

    for (key, _) in scored.iter().skip(1) {
        assert!(
            cache.contains(*key),
            "higher-retention key {key} must survive the eviction"
        );
    }
    assert!(cache.contains(999), "the incoming key must be resident");
    assert!(cache.len() <= cache.capacity());
}

// ---------------------------------------------------------------------------
// t2_2 — surprise protects retention
// ---------------------------------------------------------------------------

#[test]
fn t2_2_surprise_protected_retention() {
    let mut cache =
        CentralSurpriseCache::new(4, 1.0, 4.0, 0.00005).expect("construct central cache");
    let anchor: u64 = 7;

    assert!(
        cache
            .insert_or_update(anchor, b"anchor", 50.0, 0)
            .expect("insert anchor")
            .is_none(),
        "anchor insertion must not evict anything"
    );

    for i in 0..10_000u64 {
        let tick = i + 1;
        cache
            .insert_or_update(1_000 + i, b"routine", 0.01, tick)
            .expect("insert routine low-surprise entry");

        assert!(
            cache.contains(anchor),
            "high-surprise anchor was evicted at tick {tick}"
        );
        let score = cache
            .retention_score(anchor, tick)
            .expect("anchor must still be scored");
        assert!(
            score > 0.0,
            "anchor retention must remain positive at tick {tick}"
        );
    }

    assert!(cache.contains(anchor));
    assert!(cache.len() <= cache.capacity());
}

// ---------------------------------------------------------------------------
// t2_3 — promote before local drop
// ---------------------------------------------------------------------------

#[test]
fn t2_3_promotion_before_eviction() {
    let mut central = CentralSurpriseCache::new(8, 0.5, 0.5, 0.5).expect("construct central");
    let mut local = LocalLobeCache::new(2).expect("construct local lobe");

    local
        .insert_with_promotion(1, b"one".to_vec(), 5.0, 0, &mut central, 0.5)
        .expect("insert local key 1");
    local
        .insert_with_promotion(2, b"two".to_vec(), 6.0, 0, &mut central, 0.5)
        .expect("insert local key 2");

    assert_eq!(local.len(), 2, "local lobe must be at capacity");
    assert_eq!(
        central.len(),
        0,
        "no promotion may happen without local eviction pressure"
    );

    // Third insert forces a local eviction; every candidate is surprising
    // enough to clear the promotion threshold, so the victim must be promoted.
    local
        .insert_with_promotion(3, b"three".to_vec(), 7.0, 1, &mut central, 0.5)
        .expect("insert local key 3 under pressure");

    assert_eq!(local.len(), 2, "local capacity must still be respected");

    let victims: Vec<u64> = [1u64, 2, 3]
        .into_iter()
        .filter(|key| !local.contains(*key))
        .collect();
    assert_eq!(
        victims.len(),
        1,
        "exactly one entry must leave local storage per eviction"
    );

    let victim = victims[0];
    assert!(
        central.contains(victim),
        "victim {victim} must be promoted into the central cache before the local drop"
    );
    assert!(local.get(victim).is_none(), "victim must be gone locally");
    assert!(!central.is_empty());
    assert!(central.len() <= central.capacity());
}

// ---------------------------------------------------------------------------
// t2_4 — local / central sovereignty
// ---------------------------------------------------------------------------

#[test]
fn t2_4_local_vs_central_sovereignty() {
    let mut central = CentralSurpriseCache::new(4, 0.5, 0.5, 0.5).expect("construct central");
    let mut a = LocalLobeCache::new(2).expect("construct local A");
    let mut b = LocalLobeCache::new(2).expect("construct local B");

    a.insert_with_promotion(42, b"alpha".to_vec(), 1.0, 0, &mut central, 0.5)
        .expect("A insert");
    b.insert_with_promotion(42, b"bravo".to_vec(), 1.0, 0, &mut central, 0.5)
        .expect("B insert");

    assert_eq!(
        a.get(42),
        Some(&b"alpha"[..]),
        "local A must return its own payload"
    );
    assert_eq!(
        b.get(42),
        Some(&b"bravo"[..]),
        "local B must return its own payload for the same key"
    );

    // Churn A heavily; B and the central cache must remain intact.
    for i in 0..50u64 {
        a.insert_with_promotion(1_000 + i, b"churn".to_vec(), 9.0, i + 1, &mut central, 0.5)
            .expect("A churn insert");
    }

    assert_eq!(a.len(), 2, "A must stay within its own capacity");
    assert_eq!(b.len(), 1, "B must not be mutated by A's churn");
    assert_eq!(
        b.get(42),
        Some(&b"bravo"[..]),
        "local B was corrupted by local A activity"
    );
    assert!(
        central.len() <= central.capacity(),
        "central retention capacity must never be bypassed"
    );
}

// ---------------------------------------------------------------------------
// t2_5 — static audit: no flusher / global clear
// ---------------------------------------------------------------------------

fn locate_source(relative: &str) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));

    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.push(manifest.join(relative));
    if let Some(parent) = manifest.parent() {
        candidates.push(parent.join(relative));
        if let Some(grandparent) = parent.parent() {
            candidates.push(grandparent.join(relative));
        }
    }
    candidates.push(PathBuf::from(relative));

    for candidate in &candidates {
        if candidate.is_file() {
            return candidate.clone();
        }
    }
    panic!("could not locate {relative}; tried {candidates:?}");
}

#[test]
fn t2_5_strict_no_flusher_static_audit() {
    // Any of these would be a forbidden global flush / clear entry point.
    const FORBIDDEN: [&str; 8] = [
        "fn flush_all",
        "fn clear_all",
        "fn flush_cache",
        "fn clear_cache",
        "fn purge_all",
        "fn reset_all",
        "fn clear_global",
        "fn flush_global",
    ];

    for relative in [
        "crates/vveslin-cache/src/lib.rs",
        "crates/vveslin-cache/src/paged.rs",
    ] {
        let path = locate_source(relative);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));

        for pattern in FORBIDDEN {
            assert!(
                !source.contains(pattern),
                "forbidden global reset method `{pattern}` found in {}",
                path.display()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// t2_6 — 100k noise thrashing immunity
// ---------------------------------------------------------------------------

#[test]
fn t2_6_100k_noise_thrashing_immunity() {
    const CAPACITY: usize = 64;
    let mut cache =
        CentralSurpriseCache::new(CAPACITY, 1.0, 4.0, 0.00001).expect("construct central cache");
    let anchor: u64 = 0;

    assert!(
        cache
            .insert_or_update(anchor, b"anchor", 25.0, 0)
            .expect("insert high-surprise anchor")
            .is_none(),
        "anchor insertion must not evict anything"
    );

    for i in 1..=100_000u64 {
        cache
            .insert_or_update(i, b"noise", 0.01, i)
            .expect("insert low-surprise noise key");

        assert!(
            cache.contains(anchor),
            "high-surprise anchor evicted by noise insertion #{i}"
        );
        assert!(
            cache.len() <= CAPACITY,
            "central cache exceeded capacity at noise insertion #{i}"
        );
    }

    assert!(
        cache.contains(anchor),
        "anchor must survive all 100,000 noise insertions"
    );
    assert_eq!(cache.capacity(), CAPACITY);
    assert!(
        cache
            .retention_score(anchor, 100_001)
            .expect("anchor must still be scored")
            > 0.0,
        "anchor retention must remain positive after the noise storm"
    );
}

// ---------------------------------------------------------------------------
// t2_7 — 4 KiB paged allocator, 1M churn cycles, zero fragmentation
// ---------------------------------------------------------------------------

#[test]
fn t2_7_4kb_paged_zero_fragmentation_1m_churn() {
    const CAPACITY_PAGES: usize = 64;
    const CYCLES: u64 = 1_000_000;

    let mut alloc = PagedAllocator::new(CAPACITY_PAGES);

    assert_eq!(alloc.capacity_pages(), CAPACITY_PAGES);
    assert_eq!(alloc.free_count(), CAPACITY_PAGES);
    assert_eq!(alloc.capacity_bytes(), CAPACITY_PAGES * PAGE_SIZE);

    let payload = [0xABu8; PAGE_SIZE];
    let mut errors: u64 = 0;

    for i in 0..CYCLES {
        let page = match alloc.alloc_page() {
            Some(page) => page,
            None => {
                errors += 1;
                continue;
            }
        };

        if !alloc.is_allocated(page) {
            errors += 1;
        }
        if alloc.write_page(page, 0, &payload).is_err() {
            errors += 1;
        }
        if !alloc.free_page(page) {
            errors += 1;
        }
        if alloc.is_allocated(page) {
            errors += 1;
        }

        // Periodically verify that the free list is perfectly coalesced.
        if i % 4_096 == 0 {
            assert_eq!(
                alloc.free_count(),
                CAPACITY_PAGES,
                "fragmentation detected after {i} churn cycles"
            );
            assert_eq!(alloc.capacity_pages(), CAPACITY_PAGES);
        }
    }

    assert_eq!(errors, 0, "allocator reported errors during churn");
    assert_eq!(
        alloc.free_count(),
        CAPACITY_PAGES,
        "free page count drifted"
    );
    assert_eq!(
        alloc.capacity_pages(),
        CAPACITY_PAGES,
        "capacity changed during churn"
    );
    assert_eq!(alloc.capacity_bytes(), CAPACITY_PAGES * PAGE_SIZE);
    assert_eq!(
        alloc.free_count(),
        alloc.capacity_pages(),
        "zero fragmentation requires every page to be free"
    );
}
