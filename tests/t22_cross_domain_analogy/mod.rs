#![forbid(unsafe_code)]
//! T22 — Cross-Domain Structural Analogy Engine (`T22.1`–`T22.6`).

use std::time::Instant;

use vveslin_analogy::{AnalogyEngine, DomainStructure};
use vveslin_cache::{CentralSurpriseCache, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_LAMBDA};
use vveslin_causal::CausalDag;

fn pipe_structure(id: u64, domain: &str) -> DomainStructure {
    DomainStructure {
        id,
        domain: domain.to_string(),
        node_count: 4,
        edges: vec![(0, 1), (1, 2), (2, 3), (0, 2)],
        causal_laws: vec![("pressure".into(), "flow".into())],
        solution_steps: vec!["identify_bottleneck".into(), "widen_bypass_edge".into()],
        verified_proof: true,
    }
}

#[test]
fn t22_1_isomorphic_transfer_speedup() {
    let mut engine = AnalogyEngine::new();
    let fluid = pipe_structure(1, "fluid_dynamics");
    engine.index_structure(fluid.clone());

    let network = pipe_structure(2, "packet_routing");
    let mut net_dag = CausalDag::new();
    net_dag.add_node("pressure", 0.0).unwrap();
    net_dag.add_node("flow", 0.0).unwrap();
    net_dag.add_edge("pressure", "flow", 1.0).unwrap();

    let found = engine.lookup_isomorphic(&network).expect("isomorphic hit");
    let transfer = engine
        .try_transfer(found, &network, &net_dag, 0.8, 100)
        .expect("transfer succeeds");
    assert!(
        transfer.ticks_needed < 20,
        "transferred solution must use <20% ticks of initial solve: {}",
        transfer.ticks_needed
    );
}

#[test]
fn t22_2_false_analogy_causal_rejection() {
    let engine = AnalogyEngine::new();
    let source = pipe_structure(1, "fluid");
    let target = pipe_structure(2, "spurious_domain");

    // Target causal DAG lacks the required causal law (pressure -> flow).
    let mut bad_dag = CausalDag::new();
    bad_dag.add_node("pressure", 0.0).unwrap();
    bad_dag.add_node("flow", 0.0).unwrap();

    assert!(
        engine
            .try_transfer(&source, &target, &bad_dag, 0.6, 100)
            .is_none(),
        "superficial analogy violating causal law must be rejected"
    );
}

#[test]
fn t22_3_sub_millisecond_analogy_lookup_100k() {
    let mut engine = AnalogyEngine::new();
    for id in 0..100_000u64 {
        let s = DomainStructure {
            id,
            domain: "synthetic".to_string(),
            node_count: 4 + (id as usize % 8),
            edges: vec![(0, 1), (1, 2), (2, (id as usize % 3) + 2)],
            causal_laws: vec![],
            solution_steps: vec![],
            verified_proof: false,
        };
        engine.index_structure(s);
    }
    assert_eq!(engine.len(), 100_000);

    let query = DomainStructure {
        id: 999_999,
        domain: "query".to_string(),
        node_count: 6,
        edges: vec![(0, 1), (1, 2), (2, 4)],
        causal_laws: vec![],
        solution_steps: vec![],
        verified_proof: false,
    };

    let started = Instant::now();
    let hit = engine.lookup_isomorphic(&query);
    let elapsed = started.elapsed();
    assert!(hit.is_some());
    assert!(
        elapsed.as_micros() < 1_000,
        "100k analogy lookup took too long: {elapsed:?}"
    );
}

#[test]
fn t22_4_partial_subgraph_transfer_60_70_percent() {
    let engine = AnalogyEngine::new();
    let src = DomainStructure {
        id: 1,
        domain: "biology".to_string(),
        node_count: 5,
        edges: vec![(0, 1), (1, 2), (2, 3), (3, 4)],
        causal_laws: vec![("a".into(), "b".into())],
        solution_steps: vec!["prune_redundant_link".into()],
        verified_proof: true,
    };
    let tgt = DomainStructure {
        id: 2,
        domain: "supply_chain".to_string(),
        node_count: 5,
        edges: vec![(0, 1), (1, 2), (2, 3), (0, 4), (4, 3)], // 3/6 = 50%.. let's make 3/5 = 60%
        causal_laws: vec![],
        solution_steps: vec![],
        verified_proof: false,
    };
    let tgt_60 = DomainStructure {
        edges: vec![(0, 1), (1, 2), (2, 3), (0, 4)], // 3 shared out of 5 union = 60%
        ..tgt
    };
    let mut dag = CausalDag::new();
    dag.add_node("a", 0.0).unwrap();
    dag.add_node("b", 0.0).unwrap();
    dag.add_edge("a", "b", 1.0).unwrap();

    let m = engine.try_transfer(&src, &tgt_60, &dag, 0.6, 50).unwrap();
    assert!((0.6..=0.75).contains(&m.similarity));
}

#[test]
fn t22_5_failed_analogy_decay_isolation() {
    let mut engine = AnalogyEngine::new();
    let mut cache =
        CentralSurpriseCache::new(16, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_LAMBDA).unwrap();
    let verified_key = 999u64;
    cache
        .insert_or_update(verified_key, b"verified-proof", 5.0, 1)
        .unwrap();

    let bad_analogy = pipe_structure(42, "bad");
    engine.index_structure(bad_analogy);
    engine.record_failed_analogy(42, verified_key, &mut cache, 2);

    assert!(engine.score_of(42) < 0.5);
    assert_eq!(cache.get(verified_key, 3).unwrap(), b"verified-proof");
}

#[test]
fn t22_6_multi_hop_cross_domain_synthesis() {
    let engine = AnalogyEngine::new();
    let a = pipe_structure(1, "hydrodynamics");
    let b = pipe_structure(2, "control_theory");
    let synthesized = engine.synthesize_multi_hop(&a, &b);
    assert_eq!(synthesized.len(), 4);
    assert!(synthesized[0].starts_with("[hydrodynamics]"));
    assert!(synthesized[2].starts_with("[control_theory]"));
}
