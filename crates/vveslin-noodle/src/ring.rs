//! Single-producer / single-consumer ring buffer for noodle messages.

use core::cell::UnsafeCell;
use core::fmt;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Pads `T` to a full cache line to avoid false sharing.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct CacheAligned<T>(pub T);

/// A fixed-size, cache-line-aligned message envelope.
///
/// The field order is chosen so the layout is exactly 64 bytes wide with zero
/// wasted padding:
///
/// | field(s)                                     | width |
/// |----------------------------------------------|-------|
/// | `slot_id`, `timestamp_tick`, `payload_hash`  | 24 B  |
/// | `sender_id`, `receiver_id`, `epoch`, `priority` | 16 B |
/// | `msg_kind`, `ttl_hops`                       | 4 B   |
/// | `reserved`                                   | 20 B  |
/// | **total**                                    | 64 B  |
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoodleMessage {
    /// Monotonic slot/time identifier; doubles as the caller's sequence number.
    pub slot_id: u64,
    /// Logical tick at which the message was produced.
    pub timestamp_tick: u64,
    /// Content hash used for fast de-duplication.
    pub payload_hash: u64,
    /// Originating terminal.
    pub sender_id: u32,
    /// Destination terminal.
    pub receiver_id: u32,
    /// Epoch (generation) the message belongs to.
    pub epoch: u32,
    /// Scheduling priority in `[0.0, 1.0]`.
    pub priority: f32,
    /// Application-defined message kind.
    pub msg_kind: u16,
    /// Remaining hops before the message is dropped.
    pub ttl_hops: u16,
    /// Explicit padding, kept zeroed to leave room for future fields.
    pub reserved: [u8; 20],
}

const _: () = {
    assert!(core::mem::size_of::<NoodleMessage>() == 64);
    assert!(core::mem::align_of::<NoodleMessage>() == 64);
    assert!(core::mem::size_of::<NoodleMessage>() == super::SLOT_BYTES);
};

impl NoodleMessage {
    /// Creates a zeroed envelope from `sender_id` to `receiver_id` that may
    /// still be forwarded `ttl_hops` times.
    #[must_use]
    pub fn new(sender_id: u32, receiver_id: u32, ttl_hops: u16) -> Self {
        Self {
            slot_id: 0,
            timestamp_tick: 0,
            payload_hash: 0,
            sender_id,
            receiver_id,
            epoch: 0,
            priority: 0.0,
            msg_kind: 0,
            ttl_hops,
            reserved: [0; 20],
        }
    }

    /// Stamps the message with a sequence number (stored in `slot_id`).
    #[must_use]
    pub fn with_seq(mut self, seq: u64) -> Self {
        self.slot_id = seq;
        self
    }

    /// Returns the sequence number previously set by [`Self::with_seq`].
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.slot_id
    }
}

/// Errors produced by the ring buffer and the noodle mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NoodleError {
    /// The ring has no free slot left.
    Full,
    /// The message arrived (or was sent) with no hops remaining.
    TtlExpired,
    /// A terminal referenced by an operation is not registered.
    UnknownTerminal(u32),
    /// No edge exists for the requested `(from, to)` pair.
    UnknownEdge,
    /// The per-edge RAM budget would be exceeded.
    BackpressureRamCap,
    /// The requested capacity is not a usable power of two.
    InvalidCapacity,
    /// Another producer is concurrently executing `try_push` on this SPSC ring.
    ConcurrentProducer,
}

impl NoodleError {
    /// A short, stable, human-readable description of the error.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Full => "ring is full",
            Self::TtlExpired => "message TTL expired",
            Self::UnknownTerminal(_) => "unknown terminal",
            Self::UnknownEdge => "unknown edge",
            Self::BackpressureRamCap => "RAM cap for edge exceeded",
            Self::InvalidCapacity => "invalid ring capacity",
            Self::ConcurrentProducer => "concurrent producer on SPSC ring",
        }
    }
}

impl fmt::Display for NoodleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTerminal(id) => write!(f, "{}: {id}", self.as_str()),
            _ => f.write_str(self.as_str()),
        }
    }
}

impl std::error::Error for NoodleError {}

struct FlagGuard<'a>(&'a AtomicBool);

impl Drop for FlagGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Bounded SPSC ring. `capacity` must be a non-zero power of two.
pub struct SpscRing {
    head: CacheAligned<AtomicUsize>,
    tail: CacheAligned<AtomicUsize>,
    push_active: CacheAligned<AtomicBool>,
    pop_active: CacheAligned<AtomicBool>,
    capacity: usize,
    buf: Box<[UnsafeCell<MaybeUninit<NoodleMessage>>]>,
}

impl fmt::Debug for SpscRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpscRing")
            .field("capacity", &self.capacity)
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl SpscRing {
    /// Allocates a ring able to hold `capacity` messages without blocking.
    pub fn new(capacity: usize) -> Result<Self, NoodleError> {
        if capacity == 0 || !capacity.is_power_of_two() {
            return Err(NoodleError::InvalidCapacity);
        }
        let buf = (0..capacity)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect::<Box<[_]>>();
        Ok(Self {
            head: CacheAligned(AtomicUsize::new(0)),
            tail: CacheAligned(AtomicUsize::new(0)),
            push_active: CacheAligned(AtomicBool::new(false)),
            pop_active: CacheAligned(AtomicBool::new(false)),
            capacity,
            buf,
        })
    }

    #[inline]
    fn mask(&self) -> usize {
        self.capacity - 1
    }

    /// Producer side: enqueue one message or report why it cannot be queued.
    pub fn try_push(&self, msg: NoodleMessage) -> Result<(), NoodleError> {
        if msg.ttl_hops == 0 {
            return Err(NoodleError::TtlExpired);
        }
        if self
            .push_active
            .0
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(NoodleError::ConcurrentProducer);
        }
        let _guard = FlagGuard(&self.push_active.0);
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.capacity {
            return Err(NoodleError::Full);
        }
        let idx = head & self.mask();
        // SAFETY: `idx < capacity`, `push_active` guarantees at most one active
        // producer at a time, and `head - tail < capacity` proves this slot is
        // not visible to the consumer, so this caller has exclusive write access.
        unsafe {
            (*self.buf[idx].get()).write(msg);
        }
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Consumer side: dequeue the oldest message, if any.
    pub fn try_pop(&self) -> Option<NoodleMessage> {
        if self
            .pop_active
            .0
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }
        let _guard = FlagGuard(&self.pop_active.0);
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let idx = tail & self.mask();
        // SAFETY: `idx < capacity`, `pop_active` guarantees at most one active
        // consumer at a time, and `tail != head` proves the producer has
        // fully initialized and published this slot before advancing `head`.
        let msg = unsafe { (*self.buf[idx].get()).assume_init_read() };
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(msg)
    }

    /// Number of messages currently queued (clamped to `[0, capacity]`).
    #[must_use]
    pub fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail).min(self.capacity)
    }

    /// Maximum number of messages the ring can hold.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` when no message is queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when the ring cannot accept another message.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity
    }
}

// SAFETY: `SpscRing` uniquely owns its buffer; access to the `UnsafeCell`
// slots is arbitrated by the SPSC head/tail protocol plus `push_active` /
// `pop_active` atomic exclusion guards, so it can safely move across threads.
unsafe impl Send for SpscRing {}

// SAFETY: shared access is sound because `push_active` and `pop_active`
// serialize concurrent producers/consumers on `try_push` and `try_pop` while
// acquire/release on `head`/`tail` keeps producer and consumer slots disjoint.
unsafe impl Sync for SpscRing {}
