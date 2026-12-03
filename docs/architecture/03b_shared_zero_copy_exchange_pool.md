# 03b — Shared Zero-Copy Exchange Pool

Implemented in `crates/vveslin-exchange` (`#![forbid(unsafe_code)]`).

- **Write-Once Immutable Slots**: Producers reserve a slot via `ExchangePool::begin_write`, populate a `Arc<[u8]>` payload, and seal it via `publish` to obtain a generation-tagged 64-bit `SlotId`. Readers obtain zero-payload-copy `Arc<ExchangeSlot>` handles via `read`.
- **Epoch-Based $O(1)$ Recycler**: `free_bits: Vec<u64>` tracks free slots in 64-bit words (`trailing_zeros` claim, single-bit release). Readers pin active epochs via `pin_epoch`/`unpin_epoch`; `retire` and `reclaim_retired` only recycle slots whose retirement epoch is strictly below the minimum pinned epoch.
- **Verified-Only Promotion**: `promote_verified` requires `VerificationProof { symbolic_ok, causal_ok, adversary_ok, invariant_ok }` to have all four flags set; partial proofs return `ExchangeError::UnverifiedPromotion`.
