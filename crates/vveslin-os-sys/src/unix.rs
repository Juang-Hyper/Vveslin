//! Unix backend for the OS layer: memory-mapped files and dynamic loading.
//!
//! This file is only meaningful on Unix-like targets, so everything lives
//! behind `#[cfg(unix)]`. It talks to libc (`mmap`, `munmap`, `msync`,
//! `ftruncate`) and to the platform dynamic loader (`dlopen`, `dlsym`,
//! `dlclose`, `dlerror`) through hand-written `unsafe extern "C"`
//! declarations, so no external crate is required.

#[cfg(unix)]
pub use self::imp::{DynamicLibrary, RawMmap};

#[cfg(unix)]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;
    use std::ptr;

    // ---------------------------------------------------------------------
    // libc constants and types
    // ---------------------------------------------------------------------

    // `prot` bits.
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;

    // `flags` bits for mmap.
    const MAP_SHARED: c_int = 0x01;

    // `flags` bits for msync.
    const MS_SYNC: c_int = 0x4;

    // `flag` bits for dlopen: resolve all symbols eagerly, keep the handle
    // local to this process' symbol table.
    const RTLD_NOW: c_int = 0x2;
    const RTLD_LOCAL: c_int = 0x0;

    // Sentinel returned by mmap on failure: `(void *) -1`.
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    // `off_t` is 64-bit on all modern 64-bit Unix targets and 32-bit on the
    // remaining 32-bit ones (absent `_FILE_OFFSET_BITS`).
    #[cfg(target_pointer_width = "64")]
    type OffT = i64;
    #[cfg(not(target_pointer_width = "64"))]
    type OffT = i32;

    // ---------------------------------------------------------------------
    // Foreign function declarations
    // ---------------------------------------------------------------------

    // SAFETY: every symbol below is provided by the platform C library and
    // the dynamic loader, both of which are always linked into a Rust
    // program on Unix. The signatures mirror the POSIX / glibc / Darwin
    // prototypes exactly (matching argument widths and pointer types), so
    // calling through them is sound as long as each call site upholds its own
    // documented preconditions.
    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: OffT,
        ) -> *mut c_void;

        fn munmap(addr: *mut c_void, len: usize) -> c_int;

        fn msync(addr: *mut c_void, len: usize, flags: c_int) -> c_int;

        fn ftruncate(fd: c_int, len: OffT) -> c_int;

        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;

        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;

        fn dlclose(handle: *mut c_void) -> c_int;

        fn dlerror() -> *mut c_char;
    }

    /// Drain the loader's thread-local error state.
    ///
    /// Returns `None` when there is no pending error (i.e. `dlerror()`
    /// returned NULL), which lets callers distinguish a genuine failure from
    /// a symbol that legitimately resolves to a null address.
    fn take_dl_error() -> Option<io::Error> {
        // SAFETY: `dlerror` takes no arguments and returns either NULL or a
        // pointer to a loader-owned NUL-terminated string. Reading it clears
        // the pending error, which is exactly the behaviour we want here.
        let raw = unsafe { dlerror() };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is non-null, so it points to a valid NUL-terminated
        // string owned by the loader. We only read it here and immediately
        // copy the contents into an owned `String`, so no dangling reference
        // escapes this block.
        let message = unsafe { CStr::from_ptr(raw) }
            .to_string_lossy()
            .into_owned();
        Some(io::Error::other(message))
    }

    fn nul_error(what: &str) -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{what} contains an interior NUL byte"),
        )
    }

    // ---------------------------------------------------------------------
    // RawMmap
    // ---------------------------------------------------------------------

    /// A read/write, file-backed shared mapping.
    ///
    /// The mapping is created with `mmap(MAP_SHARED)` over an
    /// `OpenOptions`-opened file descriptor, so writes to the returned slices
    /// are visible to other processes mapping the same file. Call [`flush`]
    /// to push dirty pages back to stable storage; dropping the value unmaps
    /// the region.
    ///
    /// [`flush`]: RawMmap::flush
    pub struct RawMmap {
        /// Base address of the mapping, or null when `len == 0`.
        ptr: *mut u8,
        /// Length of the mapping in bytes.
        len: usize,
        /// The backing descriptor. Kept alive so the mapping's file stays open
        /// for the lifetime of the region.
        _file: File,
    }

    impl RawMmap {
        /// Open (or create) `path` read/write and map `len` bytes of it `MAP_SHARED`.
        ///
        /// If the file is shorter than `len`, it is extended with
        /// `ftruncate`. A zero-length mapping is allowed and yields an empty
        /// region without touching `mmap`.
        pub fn open_rw(path: &Path, len: usize) -> io::Result<Self> {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)?;

            if len > 0 {
                let current = file.metadata()?.len();
                if current < len as u64 {
                    let off_len = OffT::try_from(len).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "mmap length overflows off_t")
                    })?;
                    // SAFETY: `file` owns a live descriptor for the whole
                    // duration of this call, `ftruncate` only resizes the
                    // file that descriptor refers to, and `off_len` was checked
                    // with `OffT::try_from(len)`.
                    let rc = unsafe { ftruncate(file.as_raw_fd(), off_len) };
                    if rc != 0 {
                        return Err(io::Error::last_os_error());
                    }
                }

                // SAFETY: `file` is an open read/write descriptor, `len` is
                // non-zero, the protection matches the descriptor's access
                // mode, and a null hint lets the kernel choose the address.
                // The result is checked against `MAP_FAILED` below before the
                // pointer is ever stored.
                let base = unsafe {
                    mmap(
                        ptr::null_mut(),
                        len,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        file.as_raw_fd(),
                        0,
                    )
                };

                if base == MAP_FAILED {
                    return Err(io::Error::last_os_error());
                }

                return Ok(Self {
                    ptr: base.cast::<u8>(),
                    len,
                    _file: file,
                });
            }

            Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
                _file: file,
            })
        }

        /// View the mapping as a byte slice.
        pub fn as_slice(&self) -> &[u8] {
            let data = if self.len == 0 {
                ptr::NonNull::<u8>::dangling().as_ptr()
            } else {
                self.ptr
            };
            // SAFETY: for `len == 0` we use a dangling but non-null, aligned
            // pointer, which is valid for a zero-length slice. Otherwise `ptr`
            // points to `len` initialized, readable bytes obtained from a
            // successful `mmap`, and the returned lifetime is tied to `&self`,
            // so the region cannot be unmapped while the slice is alive.
            unsafe { std::slice::from_raw_parts(data.cast_const(), self.len) }
        }

        /// View the mapping as a mutable byte slice.
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            let data = if self.len == 0 {
                ptr::NonNull::<u8>::dangling().as_ptr()
            } else {
                self.ptr
            };
            // SAFETY: as in `as_slice`, the pointer is valid for `self.len`
            // bytes (or dangling when the length is zero). The mapping is
            // writable because it was created with `PROT_WRITE`, and the
            // returned lifetime is tied to `&mut self`, which statically
            // prevents aliasing mutable slices into the same region.
            unsafe { std::slice::from_raw_parts_mut(data, self.len) }
        }

        /// Length of the mapping in bytes.
        pub fn len(&self) -> usize {
            self.len
        }

        /// Whether the mapping is empty.
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// Synchronously flush dirty pages to the backing file (`msync`).
        pub fn flush(&self) -> io::Result<()> {
            if self.len == 0 || self.ptr.is_null() {
                return Ok(());
            }
            // SAFETY: `self.ptr` and `self.len` are exactly the base and size
            // of the live mapping created in `open_rw`, and `msync` only
            // touches pages inside that region. No aliasing rules are broken
            // because `msync` does not create Rust references.
            let rc = unsafe { msync(self.ptr.cast::<c_void>(), self.len, MS_SYNC) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for RawMmap {
        fn drop(&mut self) {
            if self.len == 0 || self.ptr.is_null() {
                return;
            }
            // SAFETY: `self.ptr` / `self.len` were returned by a successful
            // `mmap` and have not been unmapped yet; `Drop` runs at most once,
            // so this is the single `munmap` for the region. After this call
            // the struct is gone and no slice can outlive it.
            unsafe {
                munmap(self.ptr.cast::<c_void>(), self.len);
            }
        }
    }

    // SAFETY: a `RawMmap` is just an owned `mmap` region plus its `File`. The
    // region is uniquely owned (no other Rust value aliases it) and is not
    // tied to the allocating thread, so moving it to another thread is sound.
    unsafe impl Send for RawMmap {}

    // SAFETY: shared access to a `RawMmap` only exposes `&[u8]` plus `flush`,
    // both of which are safe to call concurrently: `msync` is thread-safe and
    // `&[u8]` is `Sync`. Mutation requires `&mut self`, which the borrow
    // checker serializes. Therefore `&RawMmap` may be shared across threads.
    unsafe impl Sync for RawMmap {}

    // ---------------------------------------------------------------------
    // DynamicLibrary
    // ---------------------------------------------------------------------

    /// A handle to a dynamically loaded shared object.
    ///
    /// Wraps `dlopen` / `dlsym` / `dlclose`. The handle stays loaded until the
    /// value is dropped.
    pub struct DynamicLibrary {
        handle: *mut c_void,
    }

    impl DynamicLibrary {
        /// Load the shared object at `path`.
        pub fn open(path: &str) -> io::Result<Self> {
            let c_path = CString::new(path).map_err(|_| nul_error("library path"))?;

            // Drop any error left over from a previous loader call so that the
            // check below observes only this call's outcome.
            let _ = take_dl_error();

            // SAFETY: `c_path` is a valid NUL-terminated C string that lives
            // until the end of this function, and `RTLD_NOW | RTLD_LOCAL` are
            // valid `dlopen` flags. The returned handle is validated before
            // being stored.
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };

            if handle.is_null() {
                return Err(take_dl_error().unwrap_or_else(|| io::Error::other("dlopen failed")));
            }

            Ok(Self { handle })
        }

        /// Resolve `name` to its address inside the loaded object.
        ///
        /// Returns a null pointer when the symbol exists but resolves to
        /// address zero; a genuine lookup failure yields `Err`.
        pub fn symbol(&self, name: &str) -> io::Result<*const c_void> {
            let c_name = CString::new(name).map_err(|_| nul_error("symbol name"))?;

            // Clear stale error state so `dlsym` returning NULL is
            // interpretable via `take_dl_error`.
            let _ = take_dl_error();

            // SAFETY: `self.handle` was produced by a successful `dlopen` and
            // is only released in `Drop`, so it is still a valid handle here.
            // `c_name` is a valid NUL-terminated C string that outlives the
            // call. `dlsym` only reads both arguments.
            let address = unsafe { dlsym(self.handle, c_name.as_ptr()) };

            if address.is_null() {
                if let Some(err) = take_dl_error() {
                    return Err(err);
                }
                // No error pending: the symbol really is at address zero.
                return Ok(ptr::null());
            }

            Ok(address as *const c_void)
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            if self.handle.is_null() {
                return;
            }
            // SAFETY: `self.handle` came from a successful `dlopen` that has
            // not been closed. `Drop` runs at most once, so this is the single
            // matching `dlclose`; no further use of the handle is possible
            // afterwards. `dlclose`'s return value is intentionally ignored.
            unsafe {
                dlclose(self.handle);
            }
        }
    }

    // SAFETY: the handle is owned exclusively by this value and is not
    // thread-affine; `dlclose` from a different thread than `dlopen` is
    // permitted, so the type may move between threads.
    unsafe impl Send for DynamicLibrary {}

    // SAFETY: all shared methods (`symbol`) take `&self` and only read the
    // immutable, process-global loader handle, which is thread-safe. The
    // handle is only closed through `&mut self` in `Drop`, so `&Self` may be
    // shared across threads.
    unsafe impl Sync for DynamicLibrary {}
}
