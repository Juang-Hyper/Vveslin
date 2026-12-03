//! Fixed-size paged allocator.
//!
//! `PagedAllocator` owns a pre-allocated pool of `num_pages` fixed 4096-byte
//! pages plus an O(1) free-list (`free_stack`). After construction:
//!
//! * allocation and release are `O(1)`,
//! * neither path touches the heap (no per-op allocations),
//! * there is zero external fragmentation, because every page is exactly
//!   `PAGE_SIZE` bytes and pages are never split or coalesced.
//!
//! This module is pure safe Rust: it contains no `unsafe` code.

use core::fmt;

/// Size of a single page, in bytes (4 KiB).
pub const PAGE_SIZE: usize = 4096;

/// Handle to a page inside a [`PagedAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageId(pub u32);

impl PageId {
    /// Creates a page handle from a raw index.
    #[inline]
    pub const fn new(index: u32) -> Self {
        PageId(index)
    }

    /// Raw page index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Byte offset of this page from the start of the pool.
    #[inline]
    pub const fn byte_offset(self) -> usize {
        self.0 as usize * PAGE_SIZE
    }
}

impl fmt::Display for PageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PageId({})", self.0)
    }
}

/// Errors produced by paged cache operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheError {
    /// No free page is available in the pool.
    OutOfPages,
    /// The supplied [`PageId`] does not name a live page.
    InvalidPage,
    /// The requested write range leaves the page.
    OutOfBounds,
    /// The pool was created with zero capacity.
    CapacityZero,
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            CacheError::OutOfPages => "no free pages remain in the pool",
            CacheError::InvalidPage => "page id does not name a live page",
            CacheError::OutOfBounds => "write range exceeds the page boundary",
            CacheError::CapacityZero => "allocator was created with zero capacity",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for CacheError {}

/// A pool of fixed 4 KiB pages with an O(1) free-list.
///
/// The backing storage is allocated once in [`PagedAllocator::new`]; allocation
/// and release afterwards are just a stack push/pop plus a flag flip.
pub struct PagedAllocator {
    /// Backing storage: exactly `capacity_pages()` boxed pages, never resized.
    pages: Vec<Box<[u8; PAGE_SIZE]>>,
    /// LIFO free-list of page indices. `free_stack.len() == free_count()`.
    free_stack: Vec<u32>,
    /// Liveness bitmap, indexed by page index.
    allocated: Vec<bool>,
}

impl PagedAllocator {
    /// Creates a pool of `num_pages` zeroed pages.
    ///
    /// `num_pages` is clamped to `u32::MAX` because [`PageId`] is 32-bit wide.
    /// A pool of zero pages is legal; [`PagedAllocator::alloc_page`] then
    /// always returns `None`.
    pub fn new(num_pages: usize) -> Self {
        let capacity = num_pages.min(u32::MAX as usize);

        let pages: Vec<Box<[u8; PAGE_SIZE]>> =
            (0..capacity).map(|_| Box::new([0u8; PAGE_SIZE])).collect();

        // Push descending so the first allocation hands out page 0.
        let mut free_stack: Vec<u32> = Vec::with_capacity(capacity);
        for index in (0..capacity).rev() {
            free_stack.push(index as u32);
        }

        let allocated = vec![false; capacity];

        PagedAllocator {
            pages,
            free_stack,
            allocated,
        }
    }

    /// Pops a page off the free-list. `None` when the pool is exhausted.
    #[inline]
    pub fn alloc_page(&mut self) -> Option<PageId> {
        let index = self.free_stack.pop()?;
        self.allocated[index as usize] = true;
        Some(PageId(index))
    }

    /// Returns a page to the pool.
    ///
    /// Returns `true` on success, `false` if `id` is out of range or the page
    /// was already free.
    pub fn free_page(&mut self, id: PageId) -> bool {
        let index = id.0 as usize;
        if index >= self.pages.len() || !self.allocated[index] {
            return false;
        }
        self.allocated[index] = false;
        self.free_stack.push(id.0);
        true
    }

    /// Immutable view of a live page. `None` if the id is invalid or the page
    /// is currently free.
    pub fn read_page(&self, id: PageId) -> Option<&[u8; PAGE_SIZE]> {
        let index = id.0 as usize;
        if index >= self.pages.len() || !self.allocated[index] {
            return None;
        }
        Some(self.pages[index].as_ref())
    }

    /// Copies `data` into a live page at `offset`.
    ///
    /// Fails with [`CacheError::OutOfBounds`] if `offset + data.len()` exceeds
    /// [`PAGE_SIZE`], and with [`CacheError::InvalidPage`] if the id is not a
    /// live page.
    pub fn write_page(&mut self, id: PageId, offset: usize, data: &[u8]) -> Result<(), CacheError> {
        let index = id.0 as usize;
        if index >= self.pages.len() || !self.allocated[index] {
            return Err(CacheError::InvalidPage);
        }

        let end = offset
            .checked_add(data.len())
            .ok_or(CacheError::OutOfBounds)?;
        if end > PAGE_SIZE {
            return Err(CacheError::OutOfBounds);
        }

        self.pages[index][offset..end].copy_from_slice(data);
        Ok(())
    }

    /// Number of pages currently available for allocation.
    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_stack.len()
    }

    /// Total number of pages in the pool (fixed for the allocator's lifetime).
    #[inline]
    pub fn capacity_pages(&self) -> usize {
        self.pages.len()
    }

    /// Whether `id` names a live page.
    #[inline]
    pub fn is_allocated(&self, id: PageId) -> bool {
        let index = id.0 as usize;
        index < self.pages.len() && self.allocated[index]
    }

    /// Total bytes owned by the pool (`capacity_pages() * PAGE_SIZE`).
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.pages.len() * PAGE_SIZE
    }
}

impl fmt::Debug for PagedAllocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedAllocator")
            .field("capacity_pages", &self.pages.len())
            .field("free_count", &self.free_stack.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_size_is_4k() {
        assert_eq!(PAGE_SIZE, 4096);
    }

    #[test]
    fn allocates_lowest_index_first() {
        let mut pool = PagedAllocator::new(4);
        assert_eq!(pool.capacity_pages(), 4);
        assert_eq!(pool.free_count(), 4);

        assert_eq!(pool.alloc_page(), Some(PageId(0)));
        assert_eq!(pool.alloc_page(), Some(PageId(1)));
        assert_eq!(pool.free_count(), 2);
    }

    #[test]
    fn exhaustion_and_reuse() {
        let mut pool = PagedAllocator::new(2);
        let a = pool.alloc_page().unwrap();
        let b = pool.alloc_page().unwrap();
        assert_eq!(pool.alloc_page(), None);

        assert!(pool.free_page(a));
        assert_eq!(pool.free_count(), 1);
        assert_eq!(pool.alloc_page(), Some(a));
        assert_eq!(pool.alloc_page(), None);

        assert!(pool.free_page(a));
        assert!(pool.free_page(b));
        assert_eq!(pool.free_count(), 2);
    }

    #[test]
    fn double_free_and_bad_ids_are_rejected() {
        let mut pool = PagedAllocator::new(2);
        let page = pool.alloc_page().unwrap();
        assert!(pool.free_page(page));
        assert!(!pool.free_page(page));
        assert!(!pool.free_page(PageId(99)));
        assert_eq!(pool.free_count(), 2);
    }

    #[test]
    fn write_then_read_roundtrip() {
        let mut pool = PagedAllocator::new(1);
        let page = pool.alloc_page().unwrap();

        assert!(pool.read_page(page).unwrap().iter().all(|&b| b == 0));

        pool.write_page(page, 0, b"hello").unwrap();
        pool.write_page(page, 5, b" world").unwrap();

        let bytes = pool.read_page(page).unwrap();
        assert_eq!(&bytes[..11], b"hello world");
        assert_eq!(bytes[11], 0);
    }

    #[test]
    fn write_bounds_are_enforced() {
        let mut pool = PagedAllocator::new(1);
        let page = pool.alloc_page().unwrap();

        assert_eq!(
            pool.write_page(page, PAGE_SIZE, b"x"),
            Err(CacheError::OutOfBounds)
        );
        assert_eq!(
            pool.write_page(page, PAGE_SIZE - 1, b"xy"),
            Err(CacheError::OutOfBounds)
        );
        assert_eq!(
            pool.write_page(page, usize::MAX, b"x"),
            Err(CacheError::OutOfBounds)
        );
        assert!(pool.write_page(page, PAGE_SIZE - 1, b"x").is_ok());
        assert_eq!(
            pool.write_page(page, 0, &[0u8; PAGE_SIZE][..]).map(|_| ()),
            Ok(())
        );
    }

    #[test]
    fn freed_page_is_unreadable_and_unwritable() {
        let mut pool = PagedAllocator::new(1);
        let page = pool.alloc_page().unwrap();
        pool.write_page(page, 0, b"data").unwrap();
        assert!(pool.free_page(page));

        assert!(pool.read_page(page).is_none());
        assert_eq!(
            pool.write_page(page, 0, b"data"),
            Err(CacheError::InvalidPage)
        );
        assert!(!pool.is_allocated(page));
    }

    #[test]
    fn zero_capacity_pool_never_allocates() {
        let mut pool = PagedAllocator::new(0);
        assert_eq!(pool.capacity_pages(), 0);
        assert_eq!(pool.free_count(), 0);
        assert_eq!(pool.alloc_page(), None);
        assert!(pool.read_page(PageId(0)).is_none());
        assert!(!pool.free_page(PageId(0)));
    }

    #[test]
    fn pages_are_independent() {
        let mut pool = PagedAllocator::new(2);
        let a = pool.alloc_page().unwrap();
        let b = pool.alloc_page().unwrap();
        pool.write_page(a, 0, b"aaa").unwrap();
        pool.write_page(b, 0, b"bbb").unwrap();
        assert_eq!(&pool.read_page(a).unwrap()[..3], b"aaa");
        assert_eq!(&pool.read_page(b).unwrap()[..3], b"bbb");
    }

    #[test]
    fn churn_is_stable_under_repeated_use() {
        let mut pool = PagedAllocator::new(64);
        let capacity = pool.capacity_pages();

        for _ in 0..100_000 {
            let page = pool.alloc_page().expect("page available");
            pool.write_page(page, 0, b"churn").unwrap();
            assert!(pool.free_page(page));
        }

        assert_eq!(pool.capacity_pages(), capacity);
        assert_eq!(pool.free_count(), capacity);
        assert_eq!(pool.capacity_bytes(), capacity * PAGE_SIZE);
    }

    #[test]
    fn error_display_and_source() {
        let err: &dyn std::error::Error = &CacheError::OutOfPages;
        assert!(!err.to_string().is_empty());
        assert!(err.source().is_none());
    }
}
