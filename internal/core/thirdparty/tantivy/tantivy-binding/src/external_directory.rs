// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashMap;
use std::ffi::c_void;
use std::io;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use stable_deref_trait::StableDeref;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, RamDirectory, OwnedBytes, WatchCallback,
    WatchHandle, WritePtr,
};

#[repr(C)]
pub struct ExternalMapping {
    pub data: *const u8,
    pub len: usize,
    pub owner: *mut c_void,
    pub release: extern "C" fn(*mut c_void),
}

// Ownership of context is transferred to Rust when the load entry point is
// called, including on failure. No callback may unwind across this boundary.
#[repr(C)]
#[derive(Debug)]
pub struct ExternalMappingProvider {
    pub context: *mut c_void,
    pub map: extern "C" fn(*mut c_void, *const u8, usize, *mut ExternalMapping) -> bool,
    pub release: extern "C" fn(*mut c_void),
    pub exists: extern "C" fn(*mut c_void, *const u8, usize) -> bool,
}
// Callbacks are thread-safe; published bytes are immutable.
// The context remains pinned until the final owner is released.
unsafe impl Send for ExternalMappingProvider {}
unsafe impl Sync for ExternalMappingProvider {}
impl Drop for ExternalMappingProvider {
    fn drop(&mut self) {
        (self.release)(self.context);
    }
}

struct ForeignBytes(ExternalMapping);
unsafe impl Send for ForeignBytes {}
unsafe impl Sync for ForeignBytes {}
impl Drop for ForeignBytes {
    fn drop(&mut self) {
        (self.0.release)(self.0.owner);
    }
}
impl Deref for ForeignBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // Validated on construction; the foreign owner pins the immutable span.
        unsafe { std::slice::from_raw_parts(self.0.data, self.0.len) }
    }
}
struct SharedBytes(Arc<ForeignBytes>);
impl Deref for SharedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}
// Moving/cloning the Arc never moves its foreign allocation.
unsafe impl StableDeref for SharedBytes {}

#[derive(Clone)]
pub struct ExternalDirectory {
    root: PathBuf,
    files: RamDirectory,
    provider: Arc<ExternalMappingProvider>,
    cache: Arc<Mutex<HashMap<PathBuf, Weak<ForeignBytes>>>>,
}
impl std::fmt::Debug for ExternalDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalDirectory")
            .field("root", &self.root)
            .finish()
    }
}
impl ExternalDirectory {
    pub fn open(path: &Path, provider: ExternalMappingProvider) -> tantivy::Result<Self> {
        Ok(Self {
            root: path.to_owned(),
            files: RamDirectory::create(),
            provider: Arc::new(provider),
            cache: Default::default(),
        })
    }
}
fn read_error(path: &Path, message: &str) -> OpenReadError {
    OpenReadError::wrap_io_error(io::Error::other(message), path.to_owned())
}
extern "C" fn empty_release(_: *mut c_void) {}

impl Directory for ExternalDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        if path.is_absolute()
            || path
                .components()
                .any(|p| matches!(p, std::path::Component::ParentDir))
        {
            return Err(read_error(path, "invalid relative index filename"));
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| read_error(path, "mapping cache poisoned"))?;
        if let Some(bytes) = cache.get(path).and_then(Weak::upgrade) {
            return Ok(Arc::new(OwnedBytes::new(SharedBytes(bytes))));
        }
        let full_path = self.root.join(path);
        if !self.exists(path)? {
            return Err(OpenReadError::FileDoesNotExist(path.to_owned()));
        }
        let filename = full_path
            .to_str()
            .ok_or_else(|| read_error(path, "non-UTF8 index path"))?;
        let mut view = ExternalMapping {
            data: std::ptr::null(),
            len: 0,
            owner: std::ptr::null_mut(),
            release: empty_release,
        };
        if !(self.provider.map)(
            self.provider.context,
            filename.as_ptr(),
            filename.len(),
            &mut view,
        ) {
            return Err(read_error(path, "external index mapping failed"));
        }
        let bytes = Arc::new(ForeignBytes(view));
        if bytes.0.data.is_null()
            || bytes.0.owner.is_null()
            || bytes.0.len > isize::MAX as usize
        {
            return Err(read_error(path, "invalid external index mapping"));
        }
        cache.insert(path.to_owned(), Arc::downgrade(&bytes));
        Ok(Arc::new(OwnedBytes::new(SharedBytes(bytes))))
    }
    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        if path.is_absolute() || path.components().any(|p| matches!(p, std::path::Component::ParentDir)) {
            return Err(read_error(path, "invalid relative index filename"));
        }
        let full_path = self.root.join(path);
        let name = full_path.to_str().ok_or_else(|| read_error(path, "non-UTF8 index path"))?;
        Ok((self.provider.exists)(self.provider.context, name.as_ptr(), name.len()))
    }
    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        let handle = self.get_file_handle(path)?;
        let bytes = handle.read_bytes(0..handle.len())
            .map_err(|e| OpenReadError::wrap_io_error(e, path.to_owned()))?;
        Ok(bytes.to_vec())
    }
    fn acquire_lock(&self, lock: &Lock) -> Result<DirectoryLock, LockError> {
        self.files.acquire_lock(lock)
    }
    fn watch(&self, callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        self.files.watch(callback)
    }
    fn unwatch_callbacks(&self) {
        self.files.unwatch_callbacks();
    }
    fn sync_directory(&self) -> io::Result<()> {
        self.files.sync_directory()
    }
    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        Err(DeleteError::IoError {
            io_error: Arc::new(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "external payload directory is read-only",
            )),
            filepath: path.to_owned(),
        })
    }
    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        Err(OpenWriteError::wrap_io_error(
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "external payload directory is read-only",
            ),
            path.to_owned(),
        ))
    }
    fn atomic_write(&self, _path: &Path, _data: &[u8]) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "external payload directory is read-only",
        ))
    }
}
