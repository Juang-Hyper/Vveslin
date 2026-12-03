#![forbid(unsafe_code)]
//! Two-tier surprise cache.
//!
//! * [`LocalLobeCache`] is the small, fast, front-end tier. It holds the hottest
//!   payloads and is allowed to thrash a little.
//! * [`CentralSurpriseCache`] is the larger, page-backed, long-term tier. It
//!   ranks residents with a retention score that mixes access frequency with a
//!   surprise signal and an explicit time decay, so a burst of noise keys can no
//!   longer flush out genuinely interesting ones.
//!
//! Both tiers are strictly local: there is no background/global flusher, no
//! `flush_all`, no `clear_all`. Reclamation is always driven by the caller, at
//! the exact point of insertion.

pub mod paged;

pub use paged::{CacheError, PAGE_SIZE, PageId, PagedAllocator};

use std::collections::HashMap;

/// Default shape of the retention score, for callers that just want sane
/// behaviour: surprise matters more than raw frequency, and one tick of silence
/// costs very little.
pub const DEFAULT_ALPHA: f32 = 1.0;
pub const DEFAULT_BETA: f32 = 4.0;
pub const DEFAULT_LAMBDA: f32 = 0.0005;

/// Long-term cache held in a structure-of-arrays layout over the page allocator.
///
/// Retention score of resident `i` at time `t`:
///
/// ```text
/// R_i(t) = (alpha * ln(1 + freq_i) + beta * S_i) * exp(-lambda * (t - t_last))
/// ```
///
/// Everything that reclamation needs lives in flat `Vec`s, so picking a victim
/// is a single linear scan with no pointer chasing and no page reads.
pub struct CentralSurpriseCache {
    keys: Vec<u64>,
    freqs: Vec<u32>,
    surprises: Vec<f32>,
    last_ticks: Vec<u64>,
    page_ids: Vec<PageId>,
    lengths: Vec<usize>,
    key_index: HashMap<u64, usize>,
    allocator: PagedAllocator,
    capacity: usize,
    alpha: f32,
    beta: f32,
    lambda: f32,
}

impl CentralSurpriseCache {
    /// Creates a central cache of at most `capacity` entries.
    ///
    /// `capacity` also sizes the page pool: one page per resident, never more, so
    /// page allocation cannot outrun the eviction policy.
    pub fn new(capacity: usize, alpha: f32, beta: f32, lambda: f32) -> Result<Self, CacheError> {
        if capacity == 0 {
            return Err(CacheError::CapacityZero);
        }

        Ok(Self {
            keys: Vec::with_capacity(capacity),
            freqs: Vec::with_capacity(capacity),
            surprises: Vec::with_capacity(capacity),
            last_ticks: Vec::with_capacity(capacity),
            page_ids: Vec::with_capacity(capacity),
            lengths: Vec::with_capacity(capacity),
            key_index: HashMap::with_capacity(capacity),
            allocator: PagedAllocator::new(capacity),
            capacity,
            alpha,
            beta,
            lambda,
        })
    }

    #[inline]
    fn score_at(&self, idx: usize, tick: u64) -> f32 {
        let freq = self.freqs[idx] as f32;
        let surprise = self.surprises[idx];
        let age = tick.saturating_sub(self.last_ticks[idx]) as f32;

        (self.alpha * (1.0 + freq).ln() + self.beta * surprise) * (-self.lambda * age).exp()
    }

    /// Index of the least valuable resident (lowest retention score).
    fn victim_index(&self, tick: u64) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;

        for idx in 0..self.keys.len() {
            let score = self.score_at(idx, tick);
            match best {
                // `<=` keeps the earliest index on ties, which makes eviction
                // order deterministic for equal-scoring entries.
                Some((_, best_score)) if best_score <= score => {}
                _ => best = Some((idx, score)),
            }
        }

        best.map(|(idx, _)| idx)
    }

    /// Removes `idx` from every SoA column (swap-remove) and repairs the index.
    /// Returns the evicted key together with the page it owned.
    fn take_index(&mut self, idx: usize) -> (u64, PageId) {
        let key = self.keys.swap_remove(idx);
        self.freqs.swap_remove(idx);
        self.surprises.swap_remove(idx);
        self.last_ticks.swap_remove(idx);
        let page_id = self.page_ids.swap_remove(idx);
        self.lengths.swap_remove(idx);

        self.key_index.remove(&key);

        if idx < self.keys.len() {
            let moved = self.keys[idx];
            self.key_index.insert(moved, idx);
        }

        (key, page_id)
    }

    fn evict_lowest(&mut self, tick: u64) -> Option<(u64, PageId)> {
        let idx = self.victim_index(tick)?;
        Some(self.take_index(idx))
    }

    /// Inserts `data` under `key`, or overwrites the payload of an existing key.
    ///
    /// When the cache is full the lowest-scoring resident is evicted and its page
    /// is recycled in place for the new payload (never freed back to the pool --
    /// that keeps the allocator's free list from ever double-handing a page).
    /// Returns the evicted key, if any.
    pub fn insert_or_update(
        &mut self,
        key: u64,
        data: &[u8],
        surprise: f32,
        tick: u64,
    ) -> Result<Option<u64>, CacheError> {
        // Pages are fixed-size; a payload can never span two of them.
        let len = data.len().min(PAGE_SIZE);
        let payload = &data[..len];

        if let Some(&idx) = self.key_index.get(&key) {
            let page_id = self.page_ids[idx];
            self.allocator.write_page(page_id, 0, payload)?;

            self.lengths[idx] = len;
            self.surprises[idx] = surprise;
            self.freqs[idx] = self.freqs[idx].saturating_add(1);
            self.last_ticks[idx] = tick;

            return Ok(None);
        }

        let mut evicted = None;

        let page_id = if self.keys.len() < self.capacity {
            match self.allocator.alloc_page() {
                Some(page_id) => page_id,
                None => {
                    // Unreachable by construction: the allocator has exactly
                    // `capacity` pages and we only ever recycle them. Treat it as
                    // a hard usage error rather than panicking.
                    let (victim, page_id) =
                        self.evict_lowest(tick).ok_or(CacheError::CapacityZero)?;
                    evicted = Some(victim);
                    page_id
                }
            }
        } else {
            let (victim, page_id) = self.evict_lowest(tick).ok_or(CacheError::CapacityZero)?;
            evicted = Some(victim);
            page_id
        };

        self.allocator.write_page(page_id, 0, payload)?;

        self.keys.push(key);
        self.freqs.push(1);
        self.surprises.push(surprise);
        self.last_ticks.push(tick);
        self.page_ids.push(page_id);
        self.lengths.push(len);
        self.key_index.insert(key, self.keys.len() - 1);

        Ok(evicted)
    }

    /// Looks `key` up, bumping its frequency and recency as a side effect.
    pub fn get(&mut self, key: u64, tick: u64) -> Option<&[u8]> {
        let idx = *self.key_index.get(&key)?;

        self.freqs[idx] = self.freqs[idx].saturating_add(1);
        self.last_ticks[idx] = tick;

        let page_id = self.page_ids[idx];
        let len = self.lengths[idx];
        let page = self.allocator.read_page(page_id)?;

        Some(&page[..len])
    }

    /// Current retention score of `key`, or `None` if it is not resident.
    pub fn retention_score(&self, key: u64, tick: u64) -> Option<f32> {
        let idx = *self.key_index.get(&key)?;
        Some(self.score_at(idx, tick))
    }

    /// Multiplies every resident surprise by `factor`; the usual call is once per
    /// tick with a value slightly below `1.0`.
    pub fn decay_step(&mut self, factor: f32) {
        for surprise in self.surprises.iter_mut() {
            *surprise = (*surprise * factor).max(0.0);
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn contains(&self, key: u64) -> bool {
        self.key_index.contains_key(&key)
    }
}

/// Small front-end tier that hands its dead entries to the central cache.
pub struct LocalLobeCache {
    capacity: usize,
    entries: Vec<(u64, Vec<u8>, f32, u64)>,
}

impl LocalLobeCache {
    pub fn new(capacity: usize) -> Result<Self, CacheError> {
        if capacity == 0 {
            return Err(CacheError::CapacityZero);
        }

        Ok(Self {
            capacity,
            entries: Vec::with_capacity(capacity),
        })
    }

    /// Best-effort victim: least surprising, then least recently touched.
    fn victim_index(&self) -> usize {
        let mut best = 0;

        for idx in 1..self.entries.len() {
            let (_, _, surprise, tick) = &self.entries[idx];
            let (_, _, best_surprise, best_tick) = &self.entries[best];

            if *surprise < *best_surprise || (*surprise == *best_surprise && *tick < *best_tick) {
                best = idx;
            }
        }

        best
    }

    /// Inserts into the lobe; when the lobe is full, its victim is promoted into
    /// `central` *before* being dropped locally, so no surprising payload is ever
    /// lost to a mere capacity event.
    pub fn insert_with_promotion(
        &mut self,
        key: u64,
        data: Vec<u8>,
        surprise: f32,
        tick: u64,
        central: &mut CentralSurpriseCache,
        promote_threshold: f32,
    ) -> Result<(), CacheError> {
        if let Some(slot) = self.entries.iter_mut().find(|entry| entry.0 == key) {
            slot.1 = data;
            slot.2 = surprise;
            slot.3 = tick;
            return Ok(());
        }

        if self.entries.len() >= self.capacity {
            let victim = self.victim_index();
            // Promote before removing from the lobe so a central error never
            // drops a surprising victim payload.
            if self.entries[victim].2 >= promote_threshold {
                let (victim_key, ref victim_data, victim_surprise, _) = self.entries[victim];
                central.insert_or_update(victim_key, victim_data, victim_surprise, tick)?;
            }
            self.entries.swap_remove(victim);
        }

        self.entries.push((key, data, surprise, tick));
        Ok(())
    }

    pub fn get(&self, key: u64) -> Option<&[u8]> {
        self.entries
            .iter()
            .find(|entry| entry.0 == key)
            .map(|entry| entry.1.as_slice())
    }

    pub fn contains(&self, key: u64) -> bool {
        self.entries.iter().any(|entry| entry.0 == key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No time decay, so the SoA ranking is a pure function of freq + surprise.
    fn central(capacity: usize) -> CentralSurpriseCache {
        CentralSurpriseCache::new(capacity, DEFAULT_ALPHA, DEFAULT_BETA, 0.0).unwrap()
    }

    #[test]
    fn zero_capacity_is_rejected() {
        assert!(matches!(
            CentralSurpriseCache::new(0, 1.0, 4.0, 0.0),
            Err(CacheError::CapacityZero)
        ));
        assert!(matches!(
            LocalLobeCache::new(0),
            Err(CacheError::CapacityZero)
        ));
    }

    #[test]
    fn soa_eviction_picks_lowest_score() {
        let mut cache = central(2);

        assert_eq!(cache.insert_or_update(1, b"one", 0.1, 0).unwrap(), None);
        assert_eq!(cache.insert_or_update(2, b"two", 0.9, 0).unwrap(), None);
        assert_eq!(cache.len(), 2);

        // Full: the least surprising resident (key 1) has to go.
        assert_eq!(
            cache.insert_or_update(3, b"three", 0.5, 1).unwrap(),
            Some(1)
        );

        assert!(!cache.contains(1));
        assert!(cache.contains(2) && cache.contains(3));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.capacity(), 2);
        assert_eq!(cache.get(2, 2), Some(&b"two"[..]));
        assert_eq!(cache.get(3, 2), Some(&b"three"[..]));
        assert_eq!(cache.get(1, 2), None);
    }

    #[test]
    fn surprise_protects_against_routine_churn() {
        let mut cache = central(2);
        cache.insert_or_update(10, b"surprising", 0.95, 0).unwrap();
        cache.insert_or_update(20, b"routine", 0.02, 0).unwrap();

        for tick in 100..110 {
            cache
                .insert_or_update(tick, b"middling", 0.30, tick)
                .unwrap();
        }

        assert!(
            cache.contains(10),
            "high-surprise entry was evicted by middling churn"
        );
        assert!(!cache.contains(20), "routine entry should have died first");
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(10, 200), Some(&b"surprising"[..]));
    }

    #[test]
    fn lobe_promotes_victim_before_evicting_it() {
        let mut central_cache = central(4);
        let mut lobe = LocalLobeCache::new(1).unwrap();

        lobe.insert_with_promotion(7, vec![7u8; 8], 0.9, 0, &mut central_cache, 0.5)
            .unwrap();
        assert!(lobe.contains(7));

        // Pushes key 7 out of the lobe; it must survive by being promoted.
        lobe.insert_with_promotion(8, vec![8u8; 8], 0.1, 1, &mut central_cache, 0.5)
            .unwrap();

        assert!(!lobe.contains(7), "lobe should have dropped key 7");
        assert!(lobe.contains(8));
        assert_eq!(lobe.len(), 1);
        assert!(
            central_cache.contains(7),
            "evicted lobe entry must be promoted, not dropped"
        );
        assert_eq!(central_cache.get(7, 2), Some(&[7u8; 8][..]));
        assert!(!central_cache.contains(8));
    }

    #[test]
    fn low_surprise_lobe_victim_is_just_dropped() {
        let mut central_cache = central(4);
        let mut lobe = LocalLobeCache::new(1).unwrap();

        lobe.insert_with_promotion(1, vec![1u8; 4], 0.05, 0, &mut central_cache, 0.5)
            .unwrap();
        lobe.insert_with_promotion(2, vec![2u8; 4], 0.7, 1, &mut central_cache, 0.5)
            .unwrap();

        assert!(!lobe.contains(1));
        assert!(lobe.contains(2));
        assert!(
            central_cache.is_empty(),
            "noise below the promotion threshold must not reach central"
        );
    }

    #[test]
    fn hot_key_survives_ten_thousand_noise_keys() {
        let mut cache =
            CentralSurpriseCache::new(8, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_LAMBDA).unwrap();
        let hot: &[u8] = b"hot-payload";

        cache.insert_or_update(42, hot, 0.9, 0).unwrap();

        for tick in 1..=10_000u64 {
            // The hot key keeps being touched: that is what earns it residency.
            if tick % 64 == 0 {
                cache.get(42, tick);
            }
            cache
                .insert_or_update(1_000 + tick, b"noise", 0.01, tick)
                .unwrap();
            assert!(cache.len() <= 8);
        }

        assert!(cache.contains(42), "hot key was flushed by noise thrashing");
        assert_eq!(cache.get(42, 10_001), Some(hot));
        assert_eq!(cache.len(), 8);
    }

    #[test]
    fn decay_step_shrinks_surprise_budget() {
        let mut cache = central(2);
        cache.insert_or_update(1, b"a", 1.0, 0).unwrap();
        let before = cache.retention_score(1, 0).unwrap();

        cache.decay_step(0.5);
        let after = cache.retention_score(1, 0).unwrap();

        assert!(
            after < before,
            "decay_step must lower the score: {after} !< {before}"
        );
    }
}
