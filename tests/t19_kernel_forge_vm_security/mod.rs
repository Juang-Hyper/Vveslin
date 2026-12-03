#![forbid(unsafe_code)]
//! T19 — Self-Evolving Kernel Forge & Zero-Dep VM Security (`T19.1`–`T19.6`).

use vveslin_bridge::ShadowEvaluation;
use vveslin_forge::{KernelForge, Opcode, REG_COUNT, RegisterVm, VmError};

#[test]
fn t19_1_gas_limit_infinite_loop_halt() {
    let mut vm = RegisterVm::new();
    // Jmp 0 -> infinite loop.
    let inf_loop = [Opcode::Jmp as u8, 0];
    let err = vm.execute(&inf_loop, [0; REG_COUNT], 500).unwrap_err();
    assert_eq!(err, VmError::GasExhausted { gas_used: 500 });
}

#[test]
fn t19_2_100k_mutated_bytecode_escape_fuzzing() {
    let mut vm = RegisterVm::new();
    let mut rng = 0xfeed_face_cafe_beefu64;
    let mut buf = [0u8; 32];

    for _ in 0..100_000 {
        for slot in &mut buf {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *slot = (rng >> 56) as u8;
        }
        let len = ((rng >> 24) as usize % buf.len()) + 1;
        // Must either halt cleanly or return a bounded VmError; 0 panics / 0 escapes.
        let _ = vm.execute(&buf[..len], [1, 2, -3, 100, 0, 0, 0, 0], 64);
    }
}

#[test]
fn t19_3_symbolic_equivalence_promotion_gate() {
    // Reference spec: r0 = r1 + r2
    let baseline = vec![Opcode::Add as u8, 0, 1, 2, Opcode::Halt as u8];
    let mut forge = KernelForge::new(baseline, 32);

    let test_inputs = [[0, 3, 4, 0, 0, 0, 0, 0], [0, -5, 12, 0, 0, 0, 0, 0]];
    let good_eval = ShadowEvaluation {
        baseline_accuracy: 1.0,
        shadow_accuracy: 1.0,
        baseline_p99_us: 100,
        shadow_p99_us: 90,
        failures: 0,
    };

    // Wrong candidate (subtracts instead of adds) must be rejected.
    let wrong = vec![Opcode::Sub as u8, 0, 1, 2, Opcode::Halt as u8];
    assert!(
        forge
            .try_promote(wrong, &test_inputs, |r| r[1] + r[2], good_eval, 100)
            .is_err()
    );

    // Equivalent candidate passes.
    let equiv = vec![Opcode::Add as u8, 0, 2, 1, Opcode::Halt as u8];
    assert!(
        forge
            .try_promote(equiv.clone(), &test_inputs, |r| r[1] + r[2], good_eval, 100)
            .is_ok()
    );
    assert_eq!(forge.active_bytecode(), equiv.as_slice());
}

#[test]
fn t19_4_evolutionary_regression_kill_switch() {
    let baseline = vec![Opcode::Add as u8, 0, 1, 2, Opcode::Halt as u8];
    let mut forge = KernelForge::new(baseline.clone(), 32);

    let regressed_eval = ShadowEvaluation {
        baseline_accuracy: 1.0,
        shadow_accuracy: 0.95,
        baseline_p99_us: 100,
        shadow_p99_us: 150,
        failures: 0,
    };
    assert!(
        forge
            .try_promote(
                vec![Opcode::Add as u8, 0, 2, 1, Opcode::Halt as u8],
                &[[0, 1, 2, 0, 0, 0, 0, 0]],
                |r| r[1] + r[2],
                regressed_eval,
                100,
            )
            .is_err()
    );
    forge.rollback();
    assert_eq!(forge.active_bytecode(), baseline.as_slice());
}

#[test]
fn t19_5_cross_os_bit_exact_vm_determinism() {
    // Compute (r1 * r2) + r3, store to mem[0], reload to r0, halt.
    let prog = [
        Opcode::Mul as u8,
        4,
        1,
        2,
        Opcode::Add as u8,
        4,
        4,
        3,
        Opcode::LoadImm as u8,
        5,
        0,
        Opcode::StoreMem as u8,
        5,
        4,
        Opcode::LoadMem as u8,
        0,
        5,
        Opcode::Halt as u8,
    ];
    let mut vm1 = RegisterVm::new();
    let mut vm2 = RegisterVm::new();
    let r1 = vm1.execute(&prog, [0, 6, 7, 5, 0, 0, 0, 0], 100).unwrap();
    let r2 = vm2.execute(&prog, [0, 6, 7, 5, 0, 0, 0, 0], 100).unwrap();
    assert_eq!(r1, r2);
    assert_eq!(r1.regs[0], 47);
}

#[test]
fn t19_6_code_bloat_penalty_check() {
    let baseline = vec![Opcode::Halt as u8];
    let mut forge = KernelForge::new(baseline, 12);
    let bloated = vec![Opcode::Halt as u8; 40];
    assert!(forge.bloat_penalty(&bloated) > 0.0);

    let good_eval = ShadowEvaluation {
        baseline_accuracy: 1.0,
        shadow_accuracy: 1.0,
        baseline_p99_us: 100,
        shadow_p99_us: 100,
        failures: 0,
    };
    assert!(
        forge
            .try_promote(bloated, &[[0; REG_COUNT]], |_| 0, good_eval, 100)
            .is_err()
    );
}
