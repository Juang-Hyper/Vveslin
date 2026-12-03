#![forbid(unsafe_code)]

use std::fs;
use std::sync::atomic::AtomicBool;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use vveslin_memory::{
    FastWeightMemory, InvariantGate, MemoryError, SleepConsolidator, WalMmapStore,
};
use vveslin_os_sys::RawMmap;

const DIM: usize = 16;

fn temp_wal_path(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "vveslin_t6_{tag}_{}_{nanos}.wal",
        std::process::id()
    ))
}

fn episode(i: usize) -> (Vec<f32>, Vec<f32>) {
    let mut key = vec![0.0f32; DIM];
    let mut target = vec![0.0f32; DIM];
    key[i % DIM] = 1.0;
    target[i % DIM] = 0.5 + (i as f32) * 0.01;
    (key, target)
}

fn recall_mse(
    mem: &FastWeightMemory,
    episodes: &[(Vec<f32>, Vec<f32>)],
) -> Result<f32, MemoryError> {
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for (key, target) in episodes {
        let recalled = mem.recall(key)?;
        for (r, t) in recalled.iter().zip(target.iter()) {
            let diff = r - t;
            sum += diff * diff;
            count += 1;
        }
    }
    Ok(if count == 0 { 0.0 } else { sum / count as f32 })
}

#[test]
fn t6_1_online_ttt_10k_tick_recall() -> Result<(), MemoryError> {
    let mut mem = FastWeightMemory::new(DIM, 0.4, 1.0, 0.0)?;
    let gate = InvariantGate::new(100.0);
    let pairs: Vec<_> = (0..4).map(episode).collect();

    for tick in 0..10_000usize {
        let (k, t) = &pairs[tick % pairs.len()];
        mem.update_ttt(k, t, &gate)?;
    }

    let mse = recall_mse(&mem, &pairs)?;
    assert!(mse < 1e-3, "10k-tick TTT recall MSE too high: {mse}");
    Ok(())
}

#[test]
fn t6_2_catastrophic_forgetting_ceiling() -> Result<(), MemoryError> {
    let mut mem = FastWeightMemory::new(DIM, 0.25, 1.0, 0.0)?;
    let gate = InvariantGate::new(100.0);
    let anchor_pair = episode(0);

    for _ in 0..2_000 {
        mem.update_ttt(&anchor_pair.0, &anchor_pair.1, &gate)?;
    }
    let before = recall_mse(&mem, std::slice::from_ref(&anchor_pair))?;
    assert!(before < 1e-4, "anchor episode not learned: {before}");

    mem.consolidate_anchor();
    mem.set_ewc_lambda(0.9);
    mem.set_lr(0.05);

    let distract = episode(1);
    for _ in 0..2_000 {
        mem.update_ttt(&distract.0, &distract.1, &gate)?;
    }

    let after = recall_mse(&mem, std::slice::from_ref(&anchor_pair))?;
    assert!(
        after < 0.02,
        "catastrophic forgetting ceiling breached: {after}"
    );
    Ok(())
}

#[test]
fn t6_3_invariant_gate_nan_norm_blocker() {
    let mut mem = FastWeightMemory::new(DIM, 0.1, 1.0, 0.0).expect("valid mem");
    let gate = InvariantGate::new(4.0);
    let mut bad_nan = vec![0.0f32; DIM];
    bad_nan[0] = f32::NAN;
    let target = vec![0.1f32; DIM];
    assert!(matches!(
        mem.update_ttt(&bad_nan, &target, &gate),
        Err(MemoryError::NotFinite { index: 0 })
    ));

    let oversized = vec![2.0f32; DIM]; // norm = 8.0 > 4.0
    assert!(matches!(
        mem.update_ttt(&oversized, &target, &gate),
        Err(MemoryError::NormExceeded { .. })
    ));
}

#[test]
fn t6_4_raw_mmap_crash_and_wal_recovery() -> Result<(), MemoryError> {
    let path = temp_wal_path("mmap");
    let payloads: [&[u8]; 3] = [b"alpha-record", b"beta-record", b"gamma-record"];

    {
        let mut store = WalMmapStore::open(&path, 4096)?;
        for payload in payloads {
            let _offset = store.append(payload)?;
        }
        store.flush()?;
    }

    let corrupt_at = 28 + (16 + 12) * 2 + 16;
    {
        let mut mmap = RawMmap::open_rw(&path, 4096).expect("open wal file as raw mmap");
        let slice = mmap.as_mut_slice();
        assert!(
            corrupt_at + 8 <= slice.len(),
            "corruption window must fit inside the mmap"
        );
        for byte in &mut slice[corrupt_at..corrupt_at + 8] {
            *byte = 0xFF;
        }
        mmap.flush().expect("flush corrupted mmap");
    }

    let store = WalMmapStore::open(&path, 4096)?;
    let recovered = store.recover_valid_records();
    assert_eq!(
        recovered.len(),
        2,
        "trailing corrupted record must be discarded"
    );

    let _ = fs::remove_file(&path);
    Ok(())
}

#[test]
fn t6_5_sleep_consolidation_compression() -> Result<(), MemoryError> {
    let mut mem = FastWeightMemory::new(DIM, 0.05, 0.9, 0.1)?;
    let gate = InvariantGate::default();
    let episodes: Vec<_> = (0..32).map(episode).collect();

    let before = recall_mse(&mem, &episodes)?;

    let consolidator = SleepConsolidator;
    let preempt = AtomicBool::new(false);
    let applied = consolidator.consolidate_episodes(&mut mem, &episodes, &gate, &preempt)?;

    let after = recall_mse(&mem, &episodes)?;

    assert_eq!(applied, 32, "all episodes should be applied");
    assert!(
        after < before,
        "consolidation should lower recall MSE: before={before}, after={after}"
    );

    mem.consolidate_anchor();
    assert!(
        !mem.weights().is_empty(),
        "anchor consolidation keeps weights"
    );
    Ok(())
}

#[test]
fn t6_6_idle_preemption_latency() -> Result<(), MemoryError> {
    let mut mem = FastWeightMemory::new(DIM, 0.05, 0.9, 0.1)?;
    let gate = InvariantGate::default();
    let episodes: Vec<_> = (0..32).map(episode).collect();

    let consolidator = SleepConsolidator;
    let preempt = AtomicBool::new(true);

    let started = Instant::now();
    let applied = consolidator.consolidate_episodes(&mut mem, &episodes, &gate, &preempt)?;
    let elapsed = started.elapsed();

    assert_eq!(
        applied, 0,
        "preemption must yield without applying episodes"
    );
    assert!(
        elapsed.as_millis() < 5,
        "idle preemption should yield in < 5ms, took {elapsed:?}"
    );
    Ok(())
}
