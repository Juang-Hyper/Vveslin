//! Raw, zero-dependency Win32 bindings backing `vveslin-os-sys`.
//!
//! The module exposes exactly two primitives:
//!
//! * [`RawMmap`] — a read/write, file-backed memory mapping.
//! * [`DynamicLibrary`] — a minimal `LoadLibraryW` / `GetProcAddress` wrapper.
//!
//! Everything is declared by hand against `kernel32` so the crate keeps a zero
//! dependency footprint. Every `unsafe` operation carries a `// SAFETY:`
//! justification, as required by `clippy::undocumented_unsafe_blocks`.

#[cfg(windows)]
mod imp {
    // Win32 spelling is part of the FFI contract; mirror it verbatim instead of
    // renaming symbols and losing greppability against MSDN.
    #![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

    use std::ffi::{CString, c_void};
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    // ---------------------------------------------------------------------
    // Raw Win32 types and constants.
    // ---------------------------------------------------------------------

    type Bool = i32;
    type Dword = u32;
    type Handle = *mut c_void;
    type HModule = *mut c_void;

    /// `(HANDLE)-1`, which `CreateFileW` returns on failure.
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;

    const GENERIC_READ: Dword = 0x8000_0000;
    const GENERIC_WRITE: Dword = 0x4000_0000;
    const FILE_SHARE_READ: Dword = 0x0000_0001;
    const FILE_SHARE_WRITE: Dword = 0x0000_0002;
    /// Create the file if it does not exist, otherwise open the existing one.
    const OPEN_ALWAYS: Dword = 4;
    const FILE_ATTRIBUTE_NORMAL: Dword = 0x0000_0080;
    const FILE_BEGIN: Dword = 0;
    const PAGE_READWRITE: Dword = 0x04;
    const FILE_MAP_ALL_ACCESS: Dword = 0x000F_001F;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: Dword,
            dw_share_mode: Dword,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: Dword,
            dw_flags_and_attributes: Dword,
            h_template_file: Handle,
        ) -> Handle;

        fn SetFilePointerEx(
            h_file: Handle,
            li_distance_to_move: i64,
            lp_new_file_pointer: *mut i64,
            dw_move_method: Dword,
        ) -> Bool;

        fn SetEndOfFile(h_file: Handle) -> Bool;

        fn CreateFileMappingW(
            h_file: Handle,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: Dword,
            dw_maximum_size_high: Dword,
            dw_maximum_size_low: Dword,
            lp_name: *const u16,
        ) -> Handle;

        fn MapViewOfFile(
            h_file_mapping_object: Handle,
            dw_desired_access: Dword,
            dw_file_offset_high: Dword,
            dw_file_offset_low: Dword,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;

        fn UnmapViewOfFile(lp_base_address: *const c_void) -> Bool;

        fn FlushViewOfFile(
            lp_base_address: *const c_void,
            dw_number_of_bytes_to_flush: usize,
        ) -> Bool;

        fn FlushFileBuffers(h_file: Handle) -> Bool;

        fn CloseHandle(h_object: Handle) -> Bool;

        fn GetLastError() -> Dword;

        fn LoadLibraryW(lp_lib_file_name: *const u16) -> HModule;

        fn GetProcAddress(h_module: HModule, lp_proc_name: *const u8) -> *const c_void;

        fn FreeLibrary(h_lib_module: HModule) -> Bool;
    }

    // ---------------------------------------------------------------------
    // Helpers.
    // ---------------------------------------------------------------------

    /// Converts the current thread's last Win32 error into an `io::Error`.
    fn last_error() -> io::Error {
        // SAFETY: `GetLastError` takes no arguments, never fails, and only reads
        // thread-local state; there is no precondition to violate.
        let code = unsafe { GetLastError() };
        // Windows error codes are 16-bit by convention, so this never wraps.
        io::Error::from_raw_os_error(code as i32)
    }

    /// Encodes a path as a NUL-terminated UTF-16 string for the `*W` entry
    /// points.
    fn wide_from_path(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    /// Encodes a string as a NUL-terminated UTF-16 buffer.
    fn wide_from_str(value: &str) -> Vec<u16> {
        value.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Moves `handle`'s file pointer to `len` and truncates/extends the file to
    /// that length. Newly exposed bytes are zero-filled by the filesystem.
    fn set_file_len(handle: Handle, len: usize) -> io::Result<()> {
        let distance = i64::try_from(len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "requested mapping length exceeds i64::MAX bytes",
            )
        })?;

        // SAFETY: `handle` is a valid file handle owned by the caller, and
        // `FILE_BEGIN` treats `distance` as an absolute offset. The optional
        // out-parameter is null, which the API explicitly allows.
        let ok = unsafe { SetFilePointerEx(handle, distance, ptr::null_mut(), FILE_BEGIN) };
        if ok == 0 {
            return Err(last_error());
        }

        // SAFETY: the file pointer now sits at offset `len`, so `SetEndOfFile`
        // resizes the file to exactly that length and zero-fills any extension.
        let ok = unsafe { SetEndOfFile(handle) };
        if ok == 0 {
            return Err(last_error());
        }

        Ok(())
    }

    // ---------------------------------------------------------------------
    // RawMmap
    // ---------------------------------------------------------------------

    /// A read/write, file-backed memory mapping.
    ///
    /// The mapping owns both the file handle and the mapping handle, and is the
    /// sole owner of the view it created, so it can be moved across threads.
    pub struct RawMmap {
        file_handle: Handle,
        mapping_handle: Handle,
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: `RawMmap` uniquely owns its handles and the mapped view created in
    // `open_rw`; moving it to another thread transfers that ownership and the
    // kernel mapping itself is not thread-bound. Mutation requires `&mut self`,
    // so no aliasing `&mut [u8]` can exist across threads.
    unsafe impl Send for RawMmap {}

    // SAFETY: shared access (`&RawMmap`) only ever yields `&[u8]` via
    // `as_slice`; `as_mut_slice` needs `&mut self`, so `Sync` cannot be used to
    // create aliasing mutable references. The handles are immutable state that
    // are only consumed in `Drop`, which requires exclusive ownership.
    unsafe impl Sync for RawMmap {}

    impl RawMmap {
        /// Opens (or creates) `path` and maps `len` bytes of it read/write.
        ///
        /// The file is resized to exactly `len` bytes when `len > 0`, with any
        /// newly extended region zero-filled by the filesystem.
        pub fn open_rw(path: &Path, len: usize) -> io::Result<Self> {
            let wide = wide_from_path(path);

            // SAFETY: `wide` is a valid, NUL-terminated UTF-16 buffer that
            // outlives the call. All other arguments are plain scalars; a null
            // security descriptor and template handle are explicitly allowed.
            // `OPEN_ALWAYS` creates the file when missing, else opens it.
            let file_handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    ptr::null_mut(),
                    OPEN_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    ptr::null_mut(),
                )
            };
            if file_handle == INVALID_HANDLE_VALUE {
                return Err(last_error());
            }

            // A zero-length view has nothing to map, and `CreateFileMappingW`
            // rejects zero-byte files. Represent it as an empty, handle-less
            // view; the file handle is still owned and closed in `Drop`.
            if len == 0 {
                return Ok(Self {
                    file_handle,
                    mapping_handle: ptr::null_mut(),
                    ptr: ptr::null_mut(),
                    len: 0,
                });
            }

            // From here on, every failure path must close `file_handle`.
            if let Err(err) = set_file_len(file_handle, len) {
                // SAFETY: `file_handle` is a valid handle returned by
                // `CreateFileW` above and is not used after this point.
                unsafe { CloseHandle(file_handle) };
                return Err(err);
            }

            let max_high = (len >> 32) as Dword;
            let max_low = (len & 0xFFFF_FFFF) as Dword;

            // SAFETY: `file_handle` is a live handle for a file of exactly `len`
            // bytes, so the requested maximum size is valid. A null security
            // descriptor and an unnamed mapping are explicitly allowed.
            let mapping_handle = unsafe {
                CreateFileMappingW(
                    file_handle,
                    ptr::null_mut(),
                    PAGE_READWRITE,
                    max_high,
                    max_low,
                    ptr::null(),
                )
            };
            if mapping_handle.is_null() {
                let err = last_error();
                // SAFETY: `file_handle` is still owned here and is not used
                // after this point; it is closed exactly once.
                unsafe { CloseHandle(file_handle) };
                return Err(err);
            }

            // SAFETY: `mapping_handle` is a live, read/write mapping of at least
            // `len` bytes, so mapping `len` bytes from offset zero is
            // in-bounds. The returned pointer is checked for null below.
            let base = unsafe { MapViewOfFile(mapping_handle, FILE_MAP_ALL_ACCESS, 0, 0, len) };
            if base.is_null() {
                let err = last_error();
                // SAFETY: both handles are valid and owned here; neither is used
                // after this point, so each is closed exactly once.
                unsafe {
                    CloseHandle(mapping_handle);
                    CloseHandle(file_handle);
                }
                return Err(err);
            }

            Ok(Self {
                file_handle,
                mapping_handle,
                ptr: base.cast::<u8>(),
                len,
            })
        }

        /// Returns the mapped bytes.
        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }

            // SAFETY: `self.ptr` is a live view of at least `self.len`
            // initialised bytes created in `open_rw`; `Drop` is the only place
            // that unmaps it, and the borrow of `self` keeps it alive for `'a`.
            unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>() as *const u8, self.len) }
        }

        /// Returns the mapped bytes for mutation. Changes must be published with
        /// [`RawMmap::flush`] to be durably visible to other views of the file.
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            if self.len == 0 {
                return &mut [];
            }

            // SAFETY: as in `as_slice`, `self.ptr` is a live view of `self.len`
            // initialised bytes. Requiring `&mut self` guarantees exclusive
            // access, so no other reference to this view exists for `'a`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }

        /// Returns the length of the mapping in bytes.
        pub fn len(&self) -> usize {
            self.len
        }

        /// Returns `true` when the mapping covers zero bytes.
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// Flushes the mapped view and the underlying file's buffers to disk.
        pub fn flush(&self) -> io::Result<()> {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` is the base of the live view created in
                // `open_rw`, and `self.len` is exactly its size, so flushing
                // that range is in-bounds.
                let ok = unsafe { FlushViewOfFile(self.ptr.cast::<c_void>(), self.len) };
                if ok == 0 {
                    return Err(last_error());
                }
            }

            // SAFETY: `self.file_handle` is a valid handle owned by this struct
            // for at least as long as `self` is borrowed here.
            let ok = unsafe { FlushFileBuffers(self.file_handle) };
            if ok == 0 {
                return Err(last_error());
            }

            Ok(())
        }
    }

    impl Drop for RawMmap {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was returned by `MapViewOfFile` and is
                // unmapped exactly once, here, because `Drop` runs once per
                // value and the pointer is never reused afterwards.
                unsafe { UnmapViewOfFile(self.ptr.cast::<c_void>()) };
            }

            if !self.mapping_handle.is_null() {
                // SAFETY: `self.mapping_handle` is a live, owned handle that has
                // not been closed yet; `Drop` closes it exactly once.
                unsafe { CloseHandle(self.mapping_handle) };
            }

            if !self.file_handle.is_null() && self.file_handle != INVALID_HANDLE_VALUE {
                // SAFETY: `self.file_handle` is a live, owned handle that has
                // not been closed yet; `Drop` closes it exactly once.
                unsafe { CloseHandle(self.file_handle) };
            }
        }
    }

    // ---------------------------------------------------------------------
    // DynamicLibrary
    // ---------------------------------------------------------------------

    /// A loaded dynamic library (`LoadLibraryW` / `GetProcAddress` wrapper).
    pub struct DynamicLibrary {
        module: HModule,
    }

    // SAFETY: a module handle is a process-wide identifier whose lifetime is
    // managed by the loader, which internally synchronises `LoadLibrary` /
    // `FreeLibrary`. Moving the handle to another thread transfers ownership of
    // the single reference taken in `open`, and `FreeLibrary` is only invoked
    // from `Drop`, which requires exclusive ownership.
    unsafe impl Send for DynamicLibrary {}

    // SAFETY: `GetProcAddress` may be called concurrently from any thread, and
    // `&DynamicLibrary` only exposes that read-only query. The reference count
    // is only decremented in `Drop`, which requires exclusive ownership.
    unsafe impl Sync for DynamicLibrary {}

    impl DynamicLibrary {
        /// Loads the library at `path`, incrementing its module reference count.
        pub fn open(path: &str) -> io::Result<Self> {
            let wide = wide_from_str(path);

            // SAFETY: `wide` is a valid, NUL-terminated UTF-16 buffer that
            // outlives the call; the returned handle is checked for null below.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module.is_null() {
                return Err(last_error());
            }

            Ok(Self { module })
        }

        /// Resolves `name` to the address of the exported symbol.
        ///
        /// The returned pointer must be transmuted to the correct `extern
        /// "system"` function signature before use; that step is inherently
        /// `unsafe` and is left to the caller.
        pub fn symbol(&self, name: &str) -> io::Result<*const c_void> {
            let c_name = CString::new(name).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "symbol name contains an interior NUL byte",
                )
            })?;

            // SAFETY: `self.module` is a live module handle owned by `self`, and
            // `c_name` is a NUL-terminated ASCII buffer that outlives the call.
            // The result is checked for null below before being handed out.
            let address = unsafe { GetProcAddress(self.module, c_name.as_ptr().cast::<u8>()) };
            if address.is_null() {
                return Err(last_error());
            }

            Ok(address)
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            // SAFETY: `self.module` is non-null (checked in `open`) and owned by
            // this value; `FreeLibrary` is called once here, releasing exactly
            // the reference taken in `open`.
            unsafe { FreeLibrary(self.module) };
        }
    }
}

#[cfg(windows)]
pub use self::imp::{DynamicLibrary, RawMmap};
