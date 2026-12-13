use crate::local_object_ids::redb::blocks::DEFAULT_TARGET_BLOCK_SIZE;
use crate::local_object_ids::redb::cache::RedbObjectIdCache;
use crate::local_object_ids::redb::dictionary::{BlockStorageConfig, is_legacy_format};
use crate::local_object_ids::{
    LocalObjectIdError, ObjectIdClaimer, RedbLocalObjectIdDictionary,
};
use redb::backends::InMemoryBackend;
use redb::{Builder, Database};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The name of the redb database file within the dictionary directory.
pub const DICTIONARY_DB_FILE: &str = "dictionary.redb";

/// The name of the term block file within the dictionary directory.
pub const TERMS_FILE: &str = "terms.dat";

/// The default size of redb's page cache (1 GiB, which is also redb's own default).
///
/// Reading a page that is not in redb's cache costs a system call and a copy, even if the page is
/// in the OS page cache. In the `local_object_id_growth` benchmark, a 1 GiB cache decodes random
/// ids about 40% faster than a 128 MiB cache at 20M terms. Lower this if memory is tight: 128 MiB
/// still keeps the internal levels of the B-trees of several hundred million terms in memory.
///
/// This memory is allocated by redb and is not tracked by DataFusion's memory pool.
pub const DEFAULT_REDB_CACHE_SIZE: usize = 1024 * 1024 * 1024;

/// A builder for a [`RedbLocalObjectIdDictionary`].
pub struct LocalDictionaryBuilder {
    /// The storage backend to use.
    backend: Backend,
    /// The size of the term cache. If `None`, the cache will be disabled.
    cache_size: Option<usize>,
    /// The size of redb's page cache in bytes.
    redb_cache_size: usize,
    /// The target size of the uncompressed term blocks in bytes.
    target_block_size: usize,
    /// The object id claimer to use. If `None`, the claimer will be disabled.
    claimer: Option<Arc<dyn ObjectIdClaimer>>,
}

enum Backend {
    InMemory,
    OnDisk(PathBuf),
}

impl LocalDictionaryBuilder {
    /// Creates a new [`LocalDictionaryBuilder`] for a dictionary that is kept in memory.
    pub fn new_in_memory() -> Self {
        Self::new(Backend::InMemory)
    }

    /// Creates a new [`LocalDictionaryBuilder`] for a dictionary that is stored in the directory
    /// `path`. The directory contains the files [`DICTIONARY_DB_FILE`] and [`TERMS_FILE`] and is
    /// created if it does not exist.
    pub fn new_on_disk(path: impl AsRef<Path>) -> Self {
        Self::new(Backend::OnDisk(path.as_ref().to_path_buf()))
    }

    fn new(backend: Backend) -> Self {
        Self {
            backend,
            cache_size: None,
            redb_cache_size: DEFAULT_REDB_CACHE_SIZE,
            target_block_size: DEFAULT_TARGET_BLOCK_SIZE,
            claimer: None,
        }
    }

    /// Sets the number of entries of the in-memory term cache. If `None`, there is no cache.
    pub fn with_cache_size(mut self, cache_size: Option<usize>) -> Self {
        self.cache_size = cache_size;
        self
    }

    /// Sets the size of redb's page cache in bytes (default: [`DEFAULT_REDB_CACHE_SIZE`]).
    pub fn with_redb_cache_size(mut self, redb_cache_size: usize) -> Self {
        self.redb_cache_size = redb_cache_size;
        self
    }

    /// Sets the target size of the uncompressed term blocks in bytes (default:
    /// [`DEFAULT_TARGET_BLOCK_SIZE`]).
    ///
    /// Smaller blocks make decoding scattered ids cheaper, as every block that contains a
    /// requested id must be decompressed. Larger blocks compress better. Changing this only affects
    /// blocks that are written afterward.
    pub fn with_target_block_size(mut self, target_block_size: usize) -> Self {
        self.target_block_size = target_block_size.max(1);
        self
    }

    /// Sets the object id claimer for this builder.
    pub fn with_claimer(mut self, claimer: Option<Arc<dyn ObjectIdClaimer>>) -> Self {
        self.claimer = claimer;
        self
    }

    /// Creates the [`RedbLocalObjectIdDictionary`].
    pub fn finish(self) -> Result<RedbLocalObjectIdDictionary, LocalObjectIdError> {
        let mut builder = Database::builder();
        builder.set_cache_size(self.redb_cache_size);
        let (database, blocks, path) = match self.backend {
            Backend::InMemory => (
                builder
                    .create_with_backend(InMemoryBackend::new())
                    .map_err(|e| LocalObjectIdError::Storage(e.to_string()))?,
                BlockStorageConfig::Memory,
                None,
            ),
            Backend::OnDisk(path) => (
                open_on_disk(&builder, &path)?,
                BlockStorageConfig::File(path.join(TERMS_FILE)),
                Some(path),
            ),
        };

        let cache = self.cache_size.map(RedbObjectIdCache::new);
        RedbLocalObjectIdDictionary::try_new(
            database,
            blocks,
            self.target_block_size,
            cache,
            self.claimer,
        )
        .map_err(|error| match (error, path) {
            (LocalObjectIdError::Corruption(message), Some(path)) => {
                LocalObjectIdError::Corruption(format!(
                    "{message} Delete the local dictionary '{}' to rebuild it from the global dictionary.",
                    path.display()
                ))
            }
            (error, _) => error,
        })
    }
}

/// Opens the database of the dictionary in the directory `path`.
///
/// A dictionary in an old storage format is deleted and recreated empty. It is then rebuilt from
/// the global dictionary.
fn open_on_disk(builder: &Builder, path: &Path) -> Result<Database, LocalObjectIdError> {
    let storage_error =
        |e: &dyn std::fmt::Display| LocalObjectIdError::Storage(e.to_string());

    std::fs::create_dir_all(path).map_err(|e| storage_error(&e))?;
    let db_path = path.join(DICTIONARY_DB_FILE);
    let database = builder.create(&db_path).map_err(|e| storage_error(&e))?;
    if !is_legacy_format(&database)? {
        return Ok(database);
    }

    tracing::warn!(
        "The local dictionary '{}' uses an old storage format. Deleting it to rebuild it from the global dictionary.",
        path.display()
    );
    drop(database);
    std::fs::remove_file(&db_path).map_err(|e| storage_error(&e))?;
    match std::fs::remove_file(path.join(TERMS_FILE)) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(storage_error(&e)),
    }
    builder.create(&db_path).map_err(|e| storage_error(&e))
}
