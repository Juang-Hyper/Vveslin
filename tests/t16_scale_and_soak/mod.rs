#![forbid(unsafe_code)]
//! T16 — Scale, Concurrency & Endurance Soak (`T16.1`–`T16.5`).

use std::sync::Arc;
use std::thread;

use vveslin_core::BrainRuntime;
use vveslin_exchange::ExchangePool;
use vveslin_experts::SparseRouter;
use vveslin_heartbeat::{HeartbeatBus, LobePulse, WatchdogThresholds};

#[test]
fn t16_1_16_plus_lobe_concurrency_stress() {
    let pool = Arc::new(ExchangePool::new(256).unwrap());
    let hb = Arc::new(HeartbeatBus::new(WatchdogThresholds::default()));

    let mut handles = Vec::new();
    for lobe in 0..16u32 {
        let p = Arc::clone(&pool);
        let h = Arc::clone(&hb);
        handles.push(thread::spawn(move || {
            for tick in 1..=100u64 {
                let reader_id = u64::from(lobe) + 1;
                let _ = p.pin_epoch(reader_id);
                if let Ok(ticket) = p.begin_write(lobe, 1, 0.25) {
                    let payload = vec![lobe as u8; 32];
                    if let Ok(id) = p.publish(ticket, Arc::from(payload.into_boxed_slice())) {
                        let _ = p.read(id);
                        p.advance_epoch();
                        let _ = p.retire(id);
                    }
                }
                p.unpin_epoch(reader_id);
                let _ = p.reclaim_retired();
                h.advance_tick(tick);
                h.record_pulse(
                    lobe,
                    LobePulse {
                        latency_us: 100,
                        queue_depth: 1,
                        error_rate: 0.0,
                        surprise_level: 0.1,
                        memory_bytes: 4096,
                        last_tick: tick,
                    },
                );
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    let _ = pool.reclaim_retired();
    assert_eq!(hb.snapshot_all().len(), 16);
}

#[test]
fn t16_2_memory_plateau_soak() {
    let mut brain = BrainRuntime::new(4, 64).unwrap();
    for i in 0..300u32 {
        let x = [
            (i as f32 * 0.03).sin(),
            (i as f32 * 0.05).cos(),
            0.25,
            -0.15,
        ];
        let report = brain.step_tick(&x, true).unwrap();
        assert_eq!(report.tick, u64::from(i + 1));
    }
    let tel = brain.telemetry();
    // Slot recycling keeps free slots healthy instead of leaking pool capacity.
    assert!(
        tel.free_slots >= tel.total_slots - 2,
        "exchange pool leaked slots over soak: free={} total={}",
        tel.free_slots,
        tel.total_slots
    );
    assert!(tel.healthy);
}

#[test]
fn t16_3_500_plus_expert_scaling() {
    let mut router = SparseRouter::new(8, 4, 0.1).unwrap();
    for id in 0..520u32 {
        let mut sig = vec![0.05f32; 8];
        sig[(id as usize) % 8] = 0.9;
        let w = vec![0.1f32; 8];
        router.register_active_expert(id, sig, w).unwrap();
    }
    assert_eq!(router.active_count(), 520);

    let decision = router
        .route(&[1.0, 0.2, 0.1, 0.0, 0.4, 0.3, 0.2, 0.1], 1)
        .unwrap();
    assert_eq!(decision.selected_ids.len(), 4);
}

#[test]
fn t16_4_10x_burst_recovery() {
    let mut brain = BrainRuntime::new(4, 128).unwrap();
    // Sudden 10x amplitude burst (still finite) followed by normal baseline ticks.
    for _ in 0..20 {
        let r = brain.step_tick(&[5.0, -5.0, 4.5, -4.5], true).unwrap();
        assert!(r.confidence.is_finite());
    }
    for _ in 0..20 {
        let r = brain.step_tick(&[0.2, -0.1, 0.3, 0.1], true).unwrap();
        assert!(r.confidence.is_finite());
        assert!(r.surprise.is_finite());
    }
    assert!(brain.telemetry().healthy);
}

#[test]
fn t16_5_5_domain_endurance_gauntlet() {
    let mut brain = BrainRuntime::new(4, 64).unwrap();
    let domains = [
        [0.9f32, 0.1, 0.0, 0.0],
        [0.0, 0.9, 0.1, 0.0],
        [0.0, 0.0, 0.9, 0.1],
        [0.1, 0.0, 0.0, 0.9],
        [-0.5, 0.5, -0.5, 0.5],
    ];
    for round in 0..50usize {
        let vec_in = &domains[round % domains.len()];
        let rep = brain.step_tick(vec_in, true).unwrap();
        assert!(rep.replay_digest > 0);
    }
    assert_eq!(brain.tick(), 50);
}
