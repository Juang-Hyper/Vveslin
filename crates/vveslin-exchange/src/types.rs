use std::fmt;
use std::sync::{Arc, RwLock, Weak};

/// Identifies a slot in the exchange pool.
///
/// A slot id packs a 32-bit generation and a 32-bit index. Reusing a pool
/// position bumps the generation, so stale ids never alias fresh slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotId(pub u64);

impl SlotId {
    pub fn new(generation: u32, index: u32) -> Self {
        SlotId(((generation as u64) << 32) | index as u64)
    }

    pub fn generation(&self) -> u32 {
        (self.0 >> 32) as u32
    }

    pub fn index(&self) -> u32 {
        self.0 as u32
    }
}

/// Lifecycle of an exchange slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotLifecycle {
    Free,
    Writing,
    PublishedImmutable,
    VerifiedPromoted,
    Quarantined,
}

/// Proof bundle attached to a slot before it may be promoted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerificationProof {
    pub symbolic_ok: bool,
    pub causal_ok: bool,
    pub adversary_ok: bool,
    pub invariant_ok: bool,
}

impl VerificationProof {
    pub fn is_fully_verified(&self) -> bool {
        self.symbolic_ok && self.causal_ok && self.adversary_ok && self.invariant_ok
    }
}

/// A single exchange slot holding an immutable payload once published.
#[derive(Debug, Clone)]
pub struct ExchangeSlot {
    pub id: SlotId,
    pub kind: u16,
    pub author_lobe: u32,
    pub epoch: u64,
    pub surprise: f32,
    pub payload: Arc<[u8]>,
    pub proof: Option<VerificationProof>,
    pub lifecycle: SlotLifecycle,
}

/// Errors produced by the exchange pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangeError {
    PoolExhausted,
    InvalidSlotId,
    AlreadyPublished,
    NotPublished,
    UnverifiedPromotion,
    SlotPinnedByEpoch,
    InvalidCapacity,
}

impl fmt::Display for ExchangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            ExchangeError::PoolExhausted => "exchange pool exhausted",
            ExchangeError::InvalidSlotId => "invalid slot id",
            ExchangeError::AlreadyPublished => "slot already published",
            ExchangeError::NotPublished => "slot not published",
            ExchangeError::UnverifiedPromotion => "cannot promote unverified slot",
            ExchangeError::SlotPinnedByEpoch => "slot pinned by epoch",
            ExchangeError::InvalidCapacity => "invalid capacity",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for ExchangeError {}

/// Permission to write into a slot reserved from the pool.
///
/// Dropping an unpublished ticket automatically cancels the reservation and
/// returns the slot to the pool's free list.
#[derive(Debug)]
pub struct WriteTicket {
    pub(crate) index: usize,
    pub(crate) generation: u32,
    pub(crate) kind: u16,
    pub(crate) author_lobe: u32,
    pub(crate) surprise: f32,
    pub(crate) state: Option<Weak<RwLock<crate::State>>>,
}

impl Drop for WriteTicket {
    fn drop(&mut self) {
        if let Some(weak) = self.state.take()
            && let Some(lock) = weak.upgrade()
        {
            crate::cancel_ticket(&lock, self.index, self.generation);
        }
    }
}
