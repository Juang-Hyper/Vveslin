#![forbid(unsafe_code)]
//! Self-Evolving Kernel Forge — Gas-Metered Zero-Dep Register VM (`vveslin-forge`).
//!
//! * Pure safe Rust register VM (`8` `i64` registers, `64`-slot scratch RAM)
//!   with zero OS/filesystem/network access.
//! * Hard instruction gas meter halts infinite loops in microseconds.
//! * Bounds-checked bytecode decoder handles arbitrary fuzzed/mutated payloads
//!   with zero panics and zero sandbox escapes.
//! * Enforces symbolic equivalence promotion gates, regression rollback, and
//!   code-bloat penalties.

use std::fmt;

use vveslin_bridge::ShadowEvaluation;

pub const REG_COUNT: usize = 8;
pub const SCRATCH_LEN: usize = 64;
pub const MAX_BYTECODE_LEN: usize = 256;

/// Opcodes supported by the gas-metered register VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Halt = 0x00,
    LoadImm = 0x01,  // dst, imm8 (signed)
    Add = 0x02,      // dst, src1, src2
    Sub = 0x03,      // dst, src1, src2
    Mul = 0x04,      // dst, src1, src2
    LoadMem = 0x05,  // dst, addr_reg
    StoreMem = 0x06, // addr_reg, src
    JmpIfNeg = 0x07, // reg, offset_u8 (relative/abs pc)
    Jmp = 0x08,      // target_pc_u8
}

/// VM halt/error outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmError {
    GasExhausted { gas_used: u64 },
    InvalidOpcode(u8),
    InvalidRegister(u8),
    MemoryOutOfBounds(i64),
    UnexpectedEof,
    BytecodeTooLong(usize),
}

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmError::GasExhausted { gas_used } => write!(f, "gas exhausted after {gas_used} steps"),
            VmError::InvalidOpcode(op) => write!(f, "invalid opcode 0x{op:02x}"),
            VmError::InvalidRegister(r) => write!(f, "invalid register r{r}"),
            VmError::MemoryOutOfBounds(addr) => write!(f, "scratch address out of bounds: {addr}"),
            VmError::UnexpectedEof => f.write_str("truncated bytecode instruction"),
            VmError::BytecodeTooLong(n) => write!(f, "bytecode length {n} exceeds limit"),
        }
    }
}

impl std::error::Error for VmError {}

/// Deterministic output of running a register VM program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmResult {
    pub regs: [i64; REG_COUNT],
    pub gas_used: u64,
}

/// Zero-dep gas-metered sandbox register VM.
#[derive(Debug, Clone)]
pub struct RegisterVm {
    regs: [i64; REG_COUNT],
    mem: [i64; SCRATCH_LEN],
}

impl Default for RegisterVm {
    fn default() -> Self {
        Self::new()
    }
}

impl RegisterVm {
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: [0i64; REG_COUNT],
            mem: [0i64; SCRATCH_LEN],
        }
    }

    fn read_reg(&self, r: u8) -> Result<i64, VmError> {
        self.regs
            .get(r as usize)
            .copied()
            .ok_or(VmError::InvalidRegister(r))
    }

    fn write_reg(&mut self, r: u8, val: i64) -> Result<(), VmError> {
        let slot = self
            .regs
            .get_mut(r as usize)
            .ok_or(VmError::InvalidRegister(r))?;
        *slot = val;
        Ok(())
    }

    /// Executes `bytecode` with initial `input_regs`, halting strictly within `gas_limit`.
    pub fn execute(
        &mut self,
        bytecode: &[u8],
        input_regs: [i64; REG_COUNT],
        gas_limit: u64,
    ) -> Result<VmResult, VmError> {
        if bytecode.len() > MAX_BYTECODE_LEN {
            return Err(VmError::BytecodeTooLong(bytecode.len()));
        }
        self.regs = input_regs;
        self.mem = [0i64; SCRATCH_LEN];

        let mut pc = 0usize;
        let mut gas_used = 0u64;

        while pc < bytecode.len() {
            if gas_used >= gas_limit {
                return Err(VmError::GasExhausted { gas_used });
            }
            gas_used += 1;

            let op = bytecode[pc];
            match op {
                0x00 => {
                    return Ok(VmResult {
                        regs: self.regs,
                        gas_used,
                    });
                }
                0x01 => {
                    let dst = *bytecode.get(pc + 1).ok_or(VmError::UnexpectedEof)?;
                    let imm = *bytecode.get(pc + 2).ok_or(VmError::UnexpectedEof)? as i8;
                    self.write_reg(dst, i64::from(imm))?;
                    pc += 3;
                }
                0x02..=0x04 => {
                    let dst = *bytecode.get(pc + 1).ok_or(VmError::UnexpectedEof)?;
                    let s1 = *bytecode.get(pc + 2).ok_or(VmError::UnexpectedEof)?;
                    let s2 = *bytecode.get(pc + 3).ok_or(VmError::UnexpectedEof)?;
                    let a = self.read_reg(s1)?;
                    let b = self.read_reg(s2)?;
                    let res = match op {
                        0x02 => a.wrapping_add(b),
                        0x03 => a.wrapping_sub(b),
                        _ => a.wrapping_mul(b),
                    };
                    self.write_reg(dst, res)?;
                    pc += 4;
                }
                0x05 => {
                    let dst = *bytecode.get(pc + 1).ok_or(VmError::UnexpectedEof)?;
                    let addr_r = *bytecode.get(pc + 2).ok_or(VmError::UnexpectedEof)?;
                    let addr = self.read_reg(addr_r)?;
                    if addr < 0 || (addr as usize) >= SCRATCH_LEN {
                        return Err(VmError::MemoryOutOfBounds(addr));
                    }
                    let v = self.mem[addr as usize];
                    self.write_reg(dst, v)?;
                    pc += 3;
                }
                0x06 => {
                    let addr_r = *bytecode.get(pc + 1).ok_or(VmError::UnexpectedEof)?;
                    let src = *bytecode.get(pc + 2).ok_or(VmError::UnexpectedEof)?;
                    let addr = self.read_reg(addr_r)?;
                    let v = self.read_reg(src)?;
                    if addr < 0 || (addr as usize) >= SCRATCH_LEN {
                        return Err(VmError::MemoryOutOfBounds(addr));
                    }
                    self.mem[addr as usize] = v;
                    pc += 3;
                }
                0x07 => {
                    let reg = *bytecode.get(pc + 1).ok_or(VmError::UnexpectedEof)?;
                    let target = *bytecode.get(pc + 2).ok_or(VmError::UnexpectedEof)? as usize;
                    if self.read_reg(reg)? < 0 {
                        if target >= bytecode.len() {
                            return Err(VmError::UnexpectedEof);
                        }
                        pc = target;
                    } else {
                        pc += 3;
                    }
                }
                0x08 => {
                    let target = *bytecode.get(pc + 1).ok_or(VmError::UnexpectedEof)? as usize;
                    if target >= bytecode.len() {
                        return Err(VmError::UnexpectedEof);
                    }
                    pc = target;
                }
                other => return Err(VmError::InvalidOpcode(other)),
            }
        }

        Ok(VmResult {
            regs: self.regs,
            gas_used,
        })
    }
}

/// Manages evolutionary bytecode candidates, symbolic equivalence gates,
/// bloat penalties, and regression rollback.
#[derive(Debug, Clone)]
pub struct KernelForge {
    active_bytecode: Vec<u8>,
    previous_bytecode: Vec<u8>,
    max_bloat_len: usize,
}

impl KernelForge {
    #[must_use]
    pub fn new(baseline_bytecode: Vec<u8>, max_bloat_len: usize) -> Self {
        Self {
            active_bytecode: baseline_bytecode.clone(),
            previous_bytecode: baseline_bytecode,
            max_bloat_len: max_bloat_len.clamp(8, MAX_BYTECODE_LEN),
        }
    }

    #[must_use]
    pub fn active_bytecode(&self) -> &[u8] {
        &self.active_bytecode
    }

    /// Computes a bloat penalty in `[0.0, +inf)` for oversized evolved bytecode.
    #[must_use]
    pub fn bloat_penalty(&self, bytecode: &[u8]) -> f32 {
        if bytecode.len() <= self.max_bloat_len {
            0.0
        } else {
            (bytecode.len() - self.max_bloat_len) as f32 * 0.1
        }
    }

    /// Promotes `candidate` only if it matches `reference` on all `test_inputs`,
    /// stays within `max_bloat_len`, and passes `eval` without regression.
    pub fn try_promote<F>(
        &mut self,
        candidate: Vec<u8>,
        test_inputs: &[[i64; REG_COUNT]],
        reference: F,
        eval: ShadowEvaluation,
        gas_limit: u64,
    ) -> Result<(), &'static str>
    where
        F: Fn(&[i64; REG_COUNT]) -> i64,
    {
        if candidate.len() > self.max_bloat_len {
            return Err("rejected: code-bloat ceiling exceeded");
        }
        if eval.failures > 0
            || eval.shadow_accuracy < eval.baseline_accuracy
            || eval.shadow_p99_us > eval.baseline_p99_us
        {
            return Err("rejected: evolutionary regression detected");
        }
        let mut vm = RegisterVm::new();
        for inp in test_inputs {
            let out = vm
                .execute(&candidate, *inp, gas_limit)
                .map_err(|_| "rejected: candidate VM execution failed")?;
            if out.regs[0] != reference(inp) {
                return Err("rejected: symbolic equivalence mismatch");
            }
        }
        self.previous_bytecode = self.active_bytecode.clone();
        self.active_bytecode = candidate;
        Ok(())
    }

    /// Rolls back to the last known-good bytecode upon runtime regression.
    pub fn rollback(&mut self) {
        self.active_bytecode = self.previous_bytecode.clone();
    }
}
