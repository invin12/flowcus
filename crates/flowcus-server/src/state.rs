use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use flowcus_core::AppConfig;
use flowcus_core::observability::Metrics;
use flowcus_ipfix::SessionStore;
use flowcus_storage::cache::StorageCache;

/// Shared application state available to all handlers.
#[derive(Clone)]
pub struct AppState {
    inner: Arc<AppStateInner>,
}

struct AppStateInner {
    config: AppConfig,
    metrics: Arc<Metrics>,
    query_cache: QueryCache,
    storage_cache: Arc<StorageCache>,
    part_locks: flowcus_storage::part_locks::PartLocks,
    /// Shared IPFIX session store for reading metadata (interface names, etc.).
    /// `None` when no IPFIX listener is configured (e.g. in tests).
    session_store: Option<Arc<tokio::sync::Mutex<SessionStore>>>,
    /// Path to the settings file on disk.
    settings_path: PathBuf,
    /// Mutex to serialize settings writes (load-modify-save must be atomic).
    settings_lock: tokio::sync::Mutex<()>,
    /// Sender half of the shutdown/restart signal.
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    /// Receiver half of the shutdown/restart signal.
    shutdown_rx: tokio::sync::watch::Receiver<bool>,
}

impl AppState {
    pub fn new(config: AppConfig, metrics: Arc<Metrics>, settings_path: PathBuf) -> Self {
        let query_entries = config.server.query_cache_entries;
        let cache_bytes = config.storage.storage_cache_bytes;
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        Self {
            inner: Arc::new(AppStateInner {
                config,
                metrics,
                query_cache: QueryCache::new(query_entries),
                storage_cache: Arc::new(StorageCache::new(cache_bytes)),
                part_locks: flowcus_storage::part_locks::PartLocks::new(),
                session_store: None,
                settings_path,
                settings_lock: tokio::sync::Mutex::new(()),
                shutdown_tx,
                shutdown_rx,
            }),
        }
    }

    /// Create state with an IPFIX session store for metadata access.
    pub fn with_session_store(
        config: AppConfig,
        metrics: Arc<Metrics>,
        session_store: Arc<tokio::sync::Mutex<SessionStore>>,
        settings_path: PathBuf,
        storage_cache: Arc<StorageCache>,
        part_locks: flowcus_storage::part_locks::PartLocks,
    ) -> Self {
        let query_entries = config.server.query_cache_entries;
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        Self {
            inner: Arc::new(AppStateInner {
                config,
                metrics,
                query_cache: QueryCache::new(query_entries),
                storage_cache,
                part_locks,
                session_store: Some(session_store),
                settings_path,
                settings_lock: tokio::sync::Mutex::new(()),
                shutdown_tx,
                shutdown_rx,
            }),
        }
    }

    pub fn config(&self) -> &AppConfig {
        &self.inner.config
    }

    pub fn metrics(&self) -> &Arc<Metrics> {
        &self.inner.metrics
    }

    pub fn storage_dir(&self) -> &str {
        &self.inner.config.storage.dir
    }

    pub fn granule_size(&self) -> usize {
        self.inner.config.storage.granule_size
    }

    pub fn max_aggregate_rows(&self) -> usize {
        self.inner.config.storage.max_aggregate_rows
    }

    /// Access the query result cache.
    pub fn query_cache(&self) -> &QueryCache {
        &self.inner.query_cache
    }

    /// Access the shared storage LRU cache.
    pub fn storage_cache(&self) -> &Arc<StorageCache> {
        &self.inner.storage_cache
    }

    /// Access the shared part lock registry.
    pub fn part_locks(&self) -> &flowcus_storage::part_locks::PartLocks {
        &self.inner.part_locks
    }

    /// Access the IPFIX session store (if available).
    pub fn session_store(&self) -> Option<&Arc<tokio::sync::Mutex<SessionStore>>> {
        self.inner.session_store.as_ref()
    }

    /// Path to the settings file on disk.
    pub fn settings_path(&self) -> &Path {
        &self.inner.settings_path
    }

    /// Mutex protecting load-modify-save cycles on the settings file.
    pub fn settings_lock(&self) -> &tokio::sync::Mutex<()> {
        &self.inner.settings_lock
    }

    /// Clone a receiver for the shutdown/restart signal.
    pub fn shutdown_rx(&self) -> tokio::sync::watch::Receiver<bool> {
        self.inner.shutdown_rx.clone()
    }

    /// Signal that the server should shut down and restart.
    pub fn trigger_restart(&self) {
        let _ = self.inner.shutdown_tx.send(true);
    }
}

// ---------------------------------------------------------------------------
// Query Result Cache
// ---------------------------------------------------------------------------

/// LRU-like cache for query results. Avoids re-executing identical queries
/// when the underlying data has not changed.
///
/// Invalidation strategy: each cached entry records the part count at the
/// time it was created. When parts are flushed or merged the count changes,
/// which causes cache misses without any explicit invalidation signal.
pub struct QueryCache {
    entries: Mutex<CacheInner>,
}

struct CacheInner {
    map: HashMap<u64, (CachedResult, usize)>,
    /// Insertion-order keys for LRU eviction.
    order: Vec<u64>,
    max_entries: usize,
    /// Approximate bytes currently held.
    current_bytes: usize,
    /// Max bytes budget (128 MB default).
    max_bytes: usize,
}

/// A cached query result.
#[derive(Clone)]
pub struct CachedResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub stats: CachedQueryStats,
    pub total: u64,
    pub explain: Vec<serde_json::Value>,
    /// Flush counter at cache time — monotonic, invalidates when new data arrives.
    pub flush_count: u64,
    pub created_at: Instant,
    /// Resolved time range bounds for infinite scroll pinning.
    pub time_range: crate::query::TimeRangeBounds,
    /// Unified schema columns for pinning across pagination.
    pub schema_columns: Vec<String>,
    /// Cursor for next page — flowcusRowId of the last returned row.
    pub next_cursor: Option<String>,
}

impl CachedResult {
    /// Deep size of a JSON value: header plus any heap buffers it owns.
    fn value_size(v: &serde_json::Value) -> usize {
        let overhead = std::mem::size_of::<serde_json::Value>();
        match v {
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_) => overhead,
            serde_json::Value::String(s) => overhead + s.len(),
            serde_json::Value::Array(items) => {
                overhead
                    + items
                        .iter()
                        .map(Self::value_size)
                        .sum::<usize>()
            }
            serde_json::Value::Object(map) => {
                overhead
                    + map
                        .iter()
                        .map(|(k, v)| k.len() + Self::value_size(v))
                        .sum::<usize>()
            }
        }
    }

    /// Real byte estimate for cache budgeting, including Vec headers and
    /// heap buffers of JSON strings and nested values.
    fn estimate_size(&self) -> usize {
        let string_size = |s: &String| s.len() + std::mem::size_of::<String>();
        let col_bytes: usize = self.columns.iter().map(string_size).sum();
        let row_bytes: usize = self
            .rows
            .iter()
            .map(|r| {
                std::mem::size_of::<Vec<serde_json::Value>>()
                    + r.iter().map(Self::value_size).sum::<usize>()
            })
            .sum();
        let explain_bytes: usize = self.explain.iter().map(Self::value_size).sum();
        let schema_bytes: usize = self.schema_columns.iter().map(string_size).sum();
        let cursor_bytes = self
            .next_cursor
            .as_ref()
            .map_or(0, |c| c.len() + std::mem::size_of::<String>());
        col_bytes
            + row_bytes
            + explain_bytes
            + schema_bytes
            + cursor_bytes
            + std::mem::size_of::<Self>()
    }
}

/// Cached subset of query stats (without timing info, which is per-request).
#[derive(Clone)]
pub struct CachedQueryStats {
    pub rows_scanned: u64,
    pub rows_returned: u64,
    pub total_rows: u64,
    pub parts_scanned: u64,
    pub parts_skipped: u64,
    pub bytes_read: u64,
}

/// Max byte budget for the query cache (128 MB).
const QUERY_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Cached results older than this are stale and removed.
const QUERY_CACHE_TTL: Duration = Duration::from_secs(2);

impl QueryCache {
    /// Create a new cache with the given maximum entry count.
    fn new(max_entries: usize) -> Self {
        Self {
            entries: Mutex::new(CacheInner {
                map: HashMap::new(),
                order: Vec::new(),
                max_entries,
                current_bytes: 0,
                max_bytes: QUERY_CACHE_MAX_BYTES,
            }),
        }
    }

    /// Compute a cache key from the query string and pagination params.
    pub fn cache_key(
        query: &str,
        offset: u64,
        limit: u64,
        time_range: Option<(u64, u64)>,
    ) -> u64 {
        let mut hasher = DefaultHasher::new();
        query.hash(&mut hasher);
        offset.hash(&mut hasher);
        limit.hash(&mut hasher);
        time_range.hash(&mut hasher);
        hasher.finish()
    }

    /// Look up a cached result. Returns `None` if not found, if new
    /// data has been flushed/merged, or if the entry is older than the TTL.
    #[allow(clippy::significant_drop_tightening)]
    pub fn get(&self, key: u64, current_flush_count: u64) -> Option<CachedResult> {
        let mut inner = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let (entry, _size) = inner.map.get(&key)?;
        let stale = entry.flush_count != current_flush_count
            || entry.created_at.elapsed() >= QUERY_CACHE_TTL;

        if stale {
            if let Some((_evicted, evicted_size)) = inner.map.remove(&key) {
                inner.current_bytes = inner.current_bytes.saturating_sub(evicted_size);
            }
            inner.order.retain(|k| *k != key);
            return None;
        }

        let result = entry.clone();
        inner.order.retain(|k| *k != key);
        inner.order.push(key);
        Some(result)
    }

    /// Store a query result in the cache.
    pub fn put(&self, key: u64, result: CachedResult) {
        let entry_size = result.estimate_size();
        let flush_count = result.flush_count;
        let mut inner = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Drop entries that are already stale before making room.
        inner.purge_stale(Some(flush_count));

        // Evict oldest until within both entry count and byte budget
        while (!inner.order.is_empty())
            && (inner.map.len() >= inner.max_entries
                || inner.current_bytes + entry_size > inner.max_bytes)
        {
            let oldest_key = inner.order.remove(0);
            if let Some((_evicted, evicted_size)) = inner.map.remove(&oldest_key) {
                inner.current_bytes = inner.current_bytes.saturating_sub(evicted_size);
            }
        }

        // Remove existing entry with same key if present
        if let Some((_old, old_size)) = inner.map.remove(&key) {
            inner.current_bytes = inner.current_bytes.saturating_sub(old_size);
        }
        inner.order.retain(|k| *k != key);
        inner.order.push(key);
        inner.current_bytes += entry_size;
        inner.map.insert(key, (result, entry_size));
    }

    /// Remove expired entries regardless of the current flush counter.
    /// Safe to call from a background task when the cache is idle.
    pub fn purge_expired(&self) {
        let mut inner = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.purge_stale(None);
    }

    /// Current bytes held by the cache (for tests and diagnostics).
    pub fn current_bytes(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .current_bytes
    }
}

impl CacheInner {
    /// Remove entries that are expired or, when `current_flush_count` is
    /// given, belong to an older flush/merge generation.
    fn purge_stale(&mut self, current_flush_count: Option<u64>) {
        let mut freed = 0usize;
        self.map.retain(|_key, (entry, size)| {
            let expired = entry.created_at.elapsed() >= QUERY_CACHE_TTL;
            let outdated = current_flush_count
                .is_some_and(|fc| entry.flush_count != fc);
            if expired || outdated {
                freed += *size;
                false
            } else {
                true
            }
        });
        if freed > 0 {
            self.current_bytes = self.current_bytes.saturating_sub(freed);
            let map = &self.map;
            self.order.retain(|k| map.contains_key(k));
        }
    }
}
