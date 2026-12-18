//! Per-part read/write lock registry for query-merge coordination.
//!
//! Prevents race conditions where a merge deletes source parts while a query
//! is mid-read, or a query reads a partially-written merged part.
//!
//! - **Queries** acquire a read lock before scanning a part. Multiple queries
//!   can read the same part concurrently.
//! - **Merges** acquire a write lock before deleting source parts. This blocks
//!   until all active readers finish. The write lock also covers the window
//!   between "new part fully written" and "marker removed" so queries don't
//!   see a half-ready merged part.
//! - **Timeout**: normal lock attempts have a 100 ms timeout. Query paths must
//!   fail with a retryable error rather than return partial results if they
//!   cannot acquire a complete read snapshot. Merges defer deletion if they
//!   cannot acquire every source lock.
//!
//! Power-failure safety: locks are in-memory only. On crash, all locks vanish.
//! A durable `.merging` journal maps source paths to hidden retirement paths;
//! recovery reacquires the locks and completes the atomic renames before
//! publishing the merged part.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Lock acquisition timeout.
const LOCK_TIMEOUT: Duration = Duration::from_millis(100);

/// Shared lock registry. Clone is cheap (Arc interior).
#[derive(Clone)]
pub struct PartLocks {
    inner: Arc<Mutex<HashMap<PathBuf, Arc<RwLock<()>>>>>,
}

impl Default for PartLocks {
    fn default() -> Self {
        Self::new()
    }
}

impl PartLocks {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Get or create a lock for the given part directory.
    fn get_lock(&self, part_dir: &Path) -> Arc<RwLock<()>> {
        self.inner
            .lock()
            .unwrap()
            .entry(part_dir.to_path_buf())
            .or_insert_with(|| Arc::new(RwLock::new(())))
            .clone()
    }

    /// Execute `f` while holding a read lock on `part_dir`.
    /// Returns `None` if the lock couldn't be acquired within 100 ms
    /// (merge deleting this part).
    pub fn with_read<F, R>(&self, part_dir: &Path, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let lock = self.get_lock(part_dir);
        let guard = try_read_timeout(&lock)?;
        let result = f();
        drop(guard);
        Some(result)
    }

    /// Execute `f` while holding read locks for every supplied part.
    ///
    /// Paths are sorted and deduplicated to match the multi-write lock order.
    /// If any lock cannot be acquired, the callback is not run and all
    /// previously acquired locks are released.
    pub fn with_read_many<F, R>(&self, part_dirs: &[PathBuf], f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let mut paths = part_dirs.to_vec();
        paths.sort();
        paths.dedup();

        let locks = {
            let mut map = self.inner.lock().unwrap();
            paths
                .iter()
                .map(|path| {
                    map.entry(path.clone())
                        .or_insert_with(|| Arc::new(RwLock::new(())))
                        .clone()
                })
                .collect::<Vec<_>>()
        };

        with_read_locks(&locks, f)
    }

    /// Execute `f` while holding an exclusive lock, waiting for active readers.
    ///
    /// Intended for publishing a newly-created part: it must not become
    /// visible to queries before its merge journal is durable.
    pub fn with_write_blocking<F, R>(&self, part_dir: &Path, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let lock = self.get_lock(part_dir);
        let guard = lock.write().ok()?;
        let result = f();
        drop(guard);
        Some(result)
    }

    /// Execute `f` while holding a write lock on `part_dir`.
    /// Returns `None` if the lock couldn't be acquired within 100 ms
    /// (queries still reading this part).
    pub fn with_write<F, R>(&self, part_dir: &Path, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let lock = self.get_lock(part_dir);
        let guard = try_write_timeout(&lock)?;
        let result = f();
        drop(guard);
        Some(result)
    }

    /// Execute `f` while holding write locks for every supplied part.
    ///
    /// Paths are sorted and deduplicated before locking so concurrent callers
    /// acquire locks in a consistent order. If any lock cannot be acquired,
    /// the callback is not run and all previously acquired locks are released.
    pub fn with_write_many<F, R>(&self, part_dirs: &[PathBuf], f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        let mut paths = part_dirs.to_vec();
        paths.sort();
        paths.dedup();

        // Clone every Arc while holding the registry mutex. This prevents
        // prune() from removing and recreating an entry between lookups.
        let locks = {
            let mut map = self.inner.lock().unwrap();
            paths
                .iter()
                .map(|path| {
                    map.entry(path.clone())
                        .or_insert_with(|| Arc::new(RwLock::new(())))
                        .clone()
                })
                .collect::<Vec<_>>()
        };

        with_write_locks(&locks, f)
    }

    /// Remove stale entries from the lock map. Call periodically to avoid
    /// unbounded growth from deleted parts.
    pub fn prune(&self) {
        let mut map = self.inner.lock().unwrap();
        // An entry is stale if nobody else holds a reference (strong_count == 1
        // means only the map holds it — no active lock).
        map.retain(|_, lock| Arc::strong_count(lock) > 1);
    }
}

/// Acquire all read locks in order and keep them alive through the callback.
fn with_read_locks<F, R>(locks: &[Arc<RwLock<()>>], f: F) -> Option<R>
where
    F: FnOnce() -> R,
{
    let mut guards = Vec::with_capacity(locks.len());
    for lock in locks {
        guards.push(try_read_timeout(lock)?);
    }

    let result = f();
    drop(guards);
    Some(result)
}

/// Acquire all write locks in order and keep them alive through the callback.
fn with_write_locks<F, R>(locks: &[Arc<RwLock<()>>], f: F) -> Option<R>
where
    F: FnOnce() -> R,
{
    let mut guards = Vec::with_capacity(locks.len());
    for lock in locks {
        guards.push(try_write_timeout(lock)?);
    }

    let result = f();
    drop(guards);
    Some(result)
}

/// Try to acquire a read lock within the timeout.
fn try_read_timeout(lock: &RwLock<()>) -> Option<std::sync::RwLockReadGuard<'_, ()>> {
    let deadline = Instant::now() + LOCK_TIMEOUT;
    loop {
        match lock.try_read() {
            Ok(guard) => return Some(guard),
            Err(std::sync::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return None,
        }
    }
}

/// Try to acquire a write lock within the timeout.
fn try_write_timeout(lock: &RwLock<()>) -> Option<std::sync::RwLockWriteGuard<'_, ()>> {
    let deadline = Instant::now() + LOCK_TIMEOUT;
    loop {
        match lock.try_write() {
            Ok(guard) => return Some(guard),
            Err(std::sync::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(std::sync::TryLockError::Poisoned(_)) => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PartLocks;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn multi_write_lock_does_not_run_callback_when_any_lock_is_busy() {
        let locks = PartLocks::new();
        let free = PathBuf::from("part-a");
        let busy = PathBuf::from("part-b");
        let callback_ran = AtomicBool::new(false);

        let result = locks
            .with_read(&busy, || {
                locks.with_write_many(&[free, busy], || {
                    callback_ran.store(true, Ordering::SeqCst);
                })
            })
            .expect("read lock should be acquired");

        assert!(result.is_none());
        assert!(!callback_ran.load(Ordering::SeqCst));
    }

    #[test]
    fn multi_read_lock_does_not_run_callback_when_any_lock_is_busy() {
        let locks = PartLocks::new();
        let free = PathBuf::from("read-part-a");
        let busy = PathBuf::from("read-part-b");
        let callback_ran = AtomicBool::new(false);

        let result = locks
            .with_write(&busy, || {
                locks.with_read_many(&[free, busy], || {
                    callback_ran.store(true, Ordering::SeqCst);
                })
            })
            .expect("write lock should be acquired");

        assert!(result.is_none());
        assert!(!callback_ran.load(Ordering::SeqCst));
    }

    #[test]
    fn multi_write_lock_deduplicates_paths() {
        let locks = PartLocks::new();
        let part = PathBuf::from("same-part");

        assert_eq!(
            locks.with_write_many(&[part.clone(), part], || 42),
            Some(42)
        );
    }
}
