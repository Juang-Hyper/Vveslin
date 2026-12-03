#![forbid(unsafe_code)]
//! Bounded shared-memory style exchange pool: O(1) slot allocation from a
//! bitmask free list, write-once sealing, verified-only promotion, epoch
//! pinning, and zero-payload-copy reads (`Arc<ExchangeSlot>` clones only).

pub mod types;

pub use types::{
    ExchangeError, ExchangeSlot, SlotId, SlotLifecycle, VerificationProof, WriteTicket,
};

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

/// Slots are tracked in 64-bit words so bit ops stay O(1) and allocation-free.
const SLOT_BLOCK: usize = 64;

#[derive(Debug)]
struct SlotCell {
    slot: Option<Arc<ExchangeSlot>>,
    lifecycle: SlotLifecycle,
    generation: u32,
    retired_at: Option<u64>,
}

#[derive(Debug)]
pub(crate) struct State {
    cells: Vec<SlotCell>,
    /// bit = 1 => free.
    free_bits: Vec<u64>,
    free_count: usize,
    epoch: u64,
    pins: BTreeMap<u64, u64>,
}

pub(crate) fn cancel_ticket(lock: &RwLock<State>, index: usize, generation: u32) {
    let mut state = lock.write().unwrap_or_else(|e| e.into_inner());
    let should_release = match state.cells.get_mut(index) {
        Some(cell)
            if cell.generation == generation
                && cell.lifecycle == SlotLifecycle::Writing
                && cell.slot.is_none()
                && cell.retired_at.is_none() =>
        {
            cell.lifecycle = SlotLifecycle::Free;
            cell.generation = cell.generation.wrapping_add(1);
            true
        }
        _ => false,
    };
    if should_release {
        state.release(index);
    }
}

impl State {
    fn min_pinned(&self) -> u64 {
        self.pins.values().copied().min().unwrap_or(u64::MAX)
    }

    /// O(1) claim: first set bit via `trailing_zeros`, no heap allocation.
    fn take_free(&mut self) -> Option<usize> {
        for (word_index, word) in self.free_bits.iter_mut().enumerate() {
            if *word != 0 {
                let bit = word.trailing_zeros() as usize;
                *word &= !(1u64 << bit);
                self.free_count -= 1;
                return Some(word_index * SLOT_BLOCK + bit);
            }
        }
        None
    }

    /// O(1) release: single bit set, no heap allocation.
    fn release(&mut self, index: usize) {
        let (word, bit) = (index / SLOT_BLOCK, index % SLOT_BLOCK);
        let mask = 1u64 << bit;
        debug_assert_eq!(self.free_bits[word] & mask, 0);
        if (self.free_bits[word] & mask) == 0 {
            self.free_bits[word] |= mask;
            self.free_count += 1;
        }
    }

    fn cell(&self, id: SlotId) -> Result<&SlotCell, ExchangeError> {
        match self.cells.get(id.index() as usize) {
            Some(cell) if cell.generation == id.generation() => Ok(cell),
            _ => Err(ExchangeError::InvalidSlotId),
        }
    }

    /// Resolves a slot that is readable right now (sealed or promoted, not retired).
    fn live(&self, id: SlotId) -> Result<&Arc<ExchangeSlot>, ExchangeError> {
        let cell = self.cell(id)?;
        if cell.retired_at.is_some() {
            return Err(ExchangeError::NotPublished);
        }
        match (&cell.slot, cell.lifecycle) {
            (Some(slot), SlotLifecycle::PublishedImmutable | SlotLifecycle::VerifiedPromoted) => {
                Ok(slot)
            }
            _ => Err(ExchangeError::NotPublished),
        }
    }
}

/// Thread-safe exchange slot pool. Capacity is fixed at construction.
pub struct ExchangePool {
    state: Arc<RwLock<State>>,
}

impl ExchangePool {
    /// Capacity must be non-zero and a multiple of 64 (and fit in `u32`).
    pub fn new(capacity: usize) -> Result<Self, ExchangeError> {
        if capacity == 0 || !capacity.is_multiple_of(SLOT_BLOCK) || capacity > u32::MAX as usize {
            return Err(ExchangeError::InvalidCapacity);
        }
        let state = State {
            cells: (0..capacity)
                .map(|_| SlotCell {
                    slot: None,
                    lifecycle: SlotLifecycle::Free,
                    generation: 0,
                    retired_at: None,
                })
                .collect(),
            free_bits: vec![u64::MAX; capacity / SLOT_BLOCK],
            free_count: capacity,
            epoch: 0,
            pins: BTreeMap::new(),
        };
        Ok(Self {
            state: Arc::new(RwLock::new(state)),
        })
    }

    fn read_state(&self) -> std::sync::RwLockReadGuard<'_, State> {
        self.state.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write_state(&self) -> std::sync::RwLockWriteGuard<'_, State> {
        self.state.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Claims a free slot for writing. The ticket carries generation + metadata.
    pub fn begin_write(
        &self,
        author_lobe: u32,
        kind: u16,
        surprise: f32,
    ) -> Result<WriteTicket, ExchangeError> {
        let mut state = self.write_state();
        let index = state.take_free().ok_or(ExchangeError::PoolExhausted)?;
        let cell = &mut state.cells[index];
        cell.slot = None;
        cell.retired_at = None;
        cell.lifecycle = SlotLifecycle::Writing;
        Ok(WriteTicket {
            index,
            generation: cell.generation,
            kind,
            author_lobe,
            surprise,
            state: Some(Arc::downgrade(&self.state)),
        })
    }

    /// Seals the ticket's slot as `PublishedImmutable` at the current epoch.
    pub fn publish(
        &self,
        mut ticket: WriteTicket,
        payload: Arc<[u8]>,
    ) -> Result<SlotId, ExchangeError> {
        // Disarm auto-cancel before validating so `publish` owns the reservation.
        ticket.state = None;
        let mut state = self.write_state();
        let epoch = state.epoch;
        let cell = state
            .cells
            .get_mut(ticket.index)
            .ok_or(ExchangeError::InvalidSlotId)?;
        if cell.generation != ticket.generation || cell.retired_at.is_some() {
            return Err(ExchangeError::InvalidSlotId);
        }
        match cell.lifecycle {
            SlotLifecycle::Writing => {}
            SlotLifecycle::PublishedImmutable | SlotLifecycle::VerifiedPromoted => {
                return Err(ExchangeError::AlreadyPublished);
            }
            _ => return Err(ExchangeError::NotPublished),
        }
        let id = SlotId::new(cell.generation, ticket.index as u32);
        cell.slot = Some(Arc::new(ExchangeSlot {
            id,
            kind: ticket.kind,
            author_lobe: ticket.author_lobe,
            epoch,
            surprise: ticket.surprise,
            payload,
            proof: None,
            lifecycle: SlotLifecycle::PublishedImmutable,
        }));
        cell.lifecycle = SlotLifecycle::PublishedImmutable;
        Ok(id)
    }

    /// Zero-copy read: returns a cheap `Arc` clone of the sealed slot.
    pub fn read(&self, id: SlotId) -> Result<Arc<ExchangeSlot>, ExchangeError> {
        let state = self.read_state();
        let slot = state.live(id)?;
        Ok(Arc::clone(slot))
    }

    /// Promotes a published slot to `VerifiedPromoted`; proof must be total.
    pub fn promote_verified(
        &self,
        id: SlotId,
        proof: VerificationProof,
    ) -> Result<Arc<ExchangeSlot>, ExchangeError> {
        if !proof.is_fully_verified() {
            return Err(ExchangeError::UnverifiedPromotion);
        }
        let mut state = self.write_state();
        let current = {
            let slot = state.live(id)?;
            Arc::clone(slot)
        };
        if current.lifecycle == SlotLifecycle::VerifiedPromoted {
            return Ok(current);
        }
        let promoted = Arc::new(ExchangeSlot {
            id: current.id,
            kind: current.kind,
            author_lobe: current.author_lobe,
            epoch: current.epoch,
            surprise: current.surprise,
            payload: Arc::clone(&current.payload),
            proof: Some(proof),
            lifecycle: SlotLifecycle::VerifiedPromoted,
        });
        let cell = &mut state.cells[id.index() as usize];
        cell.slot = Some(Arc::clone(&promoted));
        cell.lifecycle = SlotLifecycle::VerifiedPromoted;
        Ok(promoted)
    }

    /// Quarantines a published slot; it stops being readable.
    pub fn quarantine(&self, id: SlotId) -> Result<(), ExchangeError> {
        let mut state = self.write_state();
        let cell = state
            .cells
            .get_mut(id.index() as usize)
            .ok_or(ExchangeError::InvalidSlotId)?;
        if cell.generation != id.generation() {
            return Err(ExchangeError::InvalidSlotId);
        }
        match cell.lifecycle {
            SlotLifecycle::PublishedImmutable | SlotLifecycle::VerifiedPromoted => {
                cell.lifecycle = SlotLifecycle::Quarantined;
                Ok(())
            }
            _ => Err(ExchangeError::NotPublished),
        }
    }

    /// Pins the current epoch for a reader and returns it.
    pub fn pin_epoch(&self, reader_id: u64) -> u64 {
        let mut state = self.write_state();
        let epoch = state.epoch;
        state.pins.insert(reader_id, epoch);
        epoch
    }

    pub fn unpin_epoch(&self, reader_id: u64) {
        self.write_state().pins.remove(&reader_id);
    }

    pub fn advance_epoch(&self) -> u64 {
        let mut state = self.write_state();
        state.epoch = state.epoch.wrapping_add(1);
        state.epoch
    }

    /// Marks a slot retired at the current epoch; rejects epochs still pinned.
    pub fn retire(&self, id: SlotId) -> Result<(), ExchangeError> {
        let mut state = self.write_state();
        let now = state.epoch;
        let floor = state.min_pinned();
        let cell = state
            .cells
            .get_mut(id.index() as usize)
            .ok_or(ExchangeError::InvalidSlotId)?;
        if cell.generation != id.generation() {
            return Err(ExchangeError::InvalidSlotId);
        }
        if cell.retired_at.is_some() {
            return Ok(());
        }
        let epoch = match (&cell.slot, cell.lifecycle) {
            (
                Some(slot),
                SlotLifecycle::PublishedImmutable
                | SlotLifecycle::VerifiedPromoted
                | SlotLifecycle::Quarantined,
            ) => slot.epoch,
            _ => return Err(ExchangeError::NotPublished),
        };
        if epoch >= floor {
            return Err(ExchangeError::SlotPinnedByEpoch);
        }
        cell.retired_at = Some(now);
        Ok(())
    }

    /// Returns retired slots older than the pinned floor back to the free list.
    pub fn reclaim_retired(&self) -> usize {
        let mut state = self.write_state();
        let floor = state.min_pinned();
        let mut reclaimed = 0usize;
        for index in 0..state.cells.len() {
            let doomed = matches!(state.cells[index].retired_at, Some(at) if at < floor);
            if !doomed {
                continue;
            }
            {
                let cell = &mut state.cells[index];
                cell.slot = None;
                cell.retired_at = None;
                cell.lifecycle = SlotLifecycle::Free;
                cell.generation = cell.generation.wrapping_add(1);
            }
            state.release(index);
            reclaimed += 1;
        }
        reclaimed
    }

    pub fn free_count(&self) -> usize {
        self.read_state().free_count
    }

    pub fn capacity(&self) -> usize {
        self.read_state().cells.len()
    }

    pub fn current_epoch(&self) -> u64 {
        self.read_state().epoch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seal(pool: &ExchangePool, body: &[u8]) -> SlotId {
        let ticket = pool.begin_write(7, 3, 0.5).unwrap();
        pool.publish(ticket, Arc::from(body)).unwrap()
    }

    #[test]
    fn write_once_seal_is_immutable() {
        let pool = ExchangePool::new(64).unwrap();
        let ticket = pool.begin_write(7, 3, 0.25).unwrap();
        let (index, generation) = (ticket.index, ticket.generation);
        let id = pool.publish(ticket, Arc::from(&b"payload"[..])).unwrap();

        let slot = pool.read(id).unwrap();
        assert_eq!(&slot.payload[..], b"payload");
        assert_eq!(slot.lifecycle, SlotLifecycle::PublishedImmutable);
        assert_eq!(slot.kind, 3);
        assert_eq!(slot.author_lobe, 7);
        assert_eq!(slot.epoch, pool.current_epoch());
        assert!(slot.proof.is_none());

        let stale = WriteTicket {
            index,
            generation,
            kind: 3,
            author_lobe: 7,
            surprise: 0.5,
            state: None,
        };
        assert_eq!(
            pool.publish(stale, Arc::from(&b"again"[..])),
            Err(ExchangeError::AlreadyPublished)
        );
        assert_eq!(&pool.read(id).unwrap().payload[..], b"payload");
    }

    #[test]
    fn promotion_requires_full_proof() {
        let pool = ExchangePool::new(64).unwrap();
        let id = seal(&pool, b"x");
        let partial = VerificationProof {
            symbolic_ok: true,
            causal_ok: true,
            adversary_ok: false,
            invariant_ok: true,
        };
        assert_eq!(
            pool.promote_verified(id, partial).err(),
            Some(ExchangeError::UnverifiedPromotion)
        );
        let total = VerificationProof {
            symbolic_ok: true,
            causal_ok: true,
            adversary_ok: true,
            invariant_ok: true,
        };
        let promoted = pool.promote_verified(id, total).unwrap();
        assert_eq!(promoted.lifecycle, SlotLifecycle::VerifiedPromoted);
        assert!(promoted.proof.unwrap().is_fully_verified());
        assert_eq!(
            pool.read(id).unwrap().lifecycle,
            SlotLifecycle::VerifiedPromoted
        );
    }

    #[test]
    fn epoch_pinning_blocks_retire_until_unpinned() {
        let pool = ExchangePool::new(64).unwrap();
        let id = seal(&pool, b"pinned");
        assert_eq!(pool.pin_epoch(42), 0);
        assert_eq!(pool.retire(id), Err(ExchangeError::SlotPinnedByEpoch));
        pool.unpin_epoch(42);
        assert_eq!(pool.retire(id), Ok(()));
        assert_eq!(pool.read(id).err(), Some(ExchangeError::NotPublished));

        assert_eq!(pool.reclaim_retired(), 1);
        assert_eq!(pool.free_count(), 64);
        assert!(pool.read(id).is_err());
        // Slot id generation no longer matches: stale handles are inert.
        assert_eq!(pool.read(id).err(), Some(ExchangeError::InvalidSlotId));
    }

    #[test]
    fn exhaustion_and_recycle() {
        let pool = ExchangePool::new(64).unwrap();
        let mut tickets = Vec::new();
        for _ in 0..64 {
            tickets.push(pool.begin_write(1, 9, 0.0).unwrap());
        }
        assert_eq!(pool.free_count(), 0);
        assert_eq!(
            pool.begin_write(1, 9, 0.0).err(),
            Some(ExchangeError::PoolExhausted)
        );
        assert_eq!(pool.capacity(), 64);

        let mut ids = Vec::new();
        for ticket in tickets {
            ids.push(pool.publish(ticket, Arc::from(&b"n"[..])).unwrap());
        }
        for id in ids {
            pool.retire(id).unwrap();
        }
        assert_eq!(pool.reclaim_retired(), 64);
        assert_eq!(pool.free_count(), 64);
        assert!(pool.begin_write(1, 9, 0.0).is_ok());
    }

    #[test]
    fn abandoned_write_ticket_reclaims_slot_on_drop() {
        let pool = ExchangePool::new(64).unwrap();
        for i in 0..200 {
            let ticket = pool.begin_write(1, 2, i as f32).unwrap();
            assert_eq!(pool.free_count(), 63);
            drop(ticket);
            assert_eq!(pool.free_count(), 64);
        }
    }

    #[test]
    fn invalid_capacity_is_rejected() {
        assert_eq!(
            ExchangePool::new(0).err(),
            Some(ExchangeError::InvalidCapacity)
        );
        assert_eq!(
            ExchangePool::new(32).err(),
            Some(ExchangeError::InvalidCapacity)
        );
        assert!(ExchangePool::new(64).is_ok());
    }
}
