//! The read-only quad storage over a vortex-rdf Dictionary store.

use crate::VortexObjectIdDictionary;
use crate::error::VortexStorageError;
use crate::snapshot::VortexQuadStorageSnapshot;
use async_trait::async_trait;
use datafusion::execution::SessionState;
use rdf_fusion_common::StorageError;
use rdf_fusion_encoding::QuadStorageEncoding;
use rdf_fusion_encoding::object_id::{ObjectIdDictionary, ObjectIdEncoding};
use rdf_fusion_extensions::storage::{
    QuadStorage, QuadStorageSnapshot, QuadStorageTransaction,
};
use std::fmt::{Debug, Formatter};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use vortex_rdf_core::{LayoutStrategy, VortexRdfStore};

/// How [`VortexQuadStorage::open`] reads a file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VortexOpenMode {
    /// File-backed: the store reads the file on demand (`VortexRdfStore::from_file`).
    #[default]
    FileBacked,
    /// Read the whole file into memory.
    InMemory,
}

/// A read-only quad storage over a vortex-rdf Dictionary store without an append tail.
#[derive(Clone)]
pub struct VortexQuadStorage {
    snapshot: Arc<VortexQuadStorageSnapshot>,
}

impl Debug for VortexQuadStorage {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexQuadStorage")
            .field("snapshot", &self.snapshot)
            .finish()
    }
}

impl VortexQuadStorage {
    /// Opens the `.vortex` file at `path`.
    pub async fn open(
        path: impl AsRef<Path>,
        mode: VortexOpenMode,
    ) -> Result<Self, VortexStorageError> {
        let store = match mode {
            VortexOpenMode::FileBacked => {
                VortexRdfStore::from_file(path.as_ref()).await?
            }
            VortexOpenMode::InMemory => {
                VortexRdfStore::from_file_in_memory(path.as_ref()).await?
            }
        };
        Self::from_store(store).await
    }

    /// Wraps `store`, which must have the Dictionary layout, no append tail and a dictionary.
    pub async fn from_store(store: VortexRdfStore) -> Result<Self, VortexStorageError> {
        let layout = store.layout();
        if layout != LayoutStrategy::Dictionary {
            return Err(VortexStorageError::UnsupportedLayout(layout));
        }
        let tail_len = store.tail_len();
        if tail_len > 0 {
            return Err(VortexStorageError::AppendTail(tail_len));
        }
        let reader = store
            .dict_reader()
            .ok_or(VortexStorageError::MissingDictionary)?;
        let dictionary = Arc::new(VortexObjectIdDictionary::new(reader).await?);
        let encoding = QuadStorageEncoding::ObjectId(Arc::new(ObjectIdEncoding::new(
            Arc::clone(&dictionary) as Arc<dyn ObjectIdDictionary>,
        )));
        Ok(Self {
            snapshot: Arc::new(VortexQuadStorageSnapshot::new(
                store, dictionary, encoding,
            )),
        })
    }

    /// Splits a scan into partitions of at least `rows` rows each (at most one per target
    /// partition). The default is 65,536 rows.
    #[must_use]
    pub fn with_min_rows_per_partition(mut self, rows: NonZeroUsize) -> Self {
        self.snapshot = Arc::new(
            self.snapshot
                .as_ref()
                .clone()
                .with_min_rows_per_partition(rows),
        );
        self
    }

    /// The underlying store.
    pub fn store(&self) -> &VortexRdfStore {
        self.snapshot.store()
    }

    /// The object-id dictionary over the store's terms.
    pub fn dictionary(&self) -> &Arc<VortexObjectIdDictionary> {
        self.snapshot.dictionary()
    }
}

#[async_trait]
impl QuadStorage for VortexQuadStorage {
    fn encoding(&self) -> QuadStorageEncoding {
        self.snapshot.encoding().clone()
    }

    fn object_id_mapping(&self) -> Option<Arc<dyn ObjectIdDictionary>> {
        Some(Arc::clone(self.dictionary()) as Arc<dyn ObjectIdDictionary>)
    }

    async fn snapshot(&self) -> Result<Arc<dyn QuadStorageSnapshot>, StorageError> {
        Ok(Arc::clone(&self.snapshot) as Arc<dyn QuadStorageSnapshot>)
    }

    async fn begin_transaction(
        &self,
        _session: &SessionState,
    ) -> Result<Box<dyn QuadStorageTransaction>, StorageError> {
        Err(VortexStorageError::ReadOnly.into())
    }

    async fn optimize(&self, _state: &SessionState) -> Result<(), StorageError> {
        Ok(())
    }

    async fn validate(&self, _state: &SessionState) -> Result<(), StorageError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{FIXTURE_NQUADS, Fixture, FixtureStore, quad_pattern};
    use datafusion::prelude::SessionContext;
    use futures::stream;
    use oxrdfio::{RdfFormat, RdfParser};
    use rdf_fusion_common::{ActiveGraph, BlankNodeMatchingMode};
    use rdf_fusion_encoding::object_id::ObjectIdDataType;
    use vortex_rdf_core::{RawQuad, VortexRdfError};

    fn raw_quads(nquads: &str) -> Vec<Result<RawQuad, VortexRdfError>> {
        RdfParser::from_format(RdfFormat::NQuads)
            .for_slice(nquads.as_bytes())
            .map(|quad| Ok(RawQuad::from_quad(&quad.expect("valid N-Quads"))))
            .collect()
    }

    async fn fixture() -> Fixture {
        Fixture::new(FixtureStore::Resident).await
    }

    #[tokio::test]
    async fn refuses_string_layouts() {
        let store = VortexRdfStore::from_quads(
            stream::iter(raw_quads(FIXTURE_NQUADS)),
            LayoutStrategy::Default,
            vec![],
        )
        .await
        .expect("store builds");
        let error = VortexQuadStorage::from_store(store).await.unwrap_err();
        assert!(
            matches!(
                error,
                VortexStorageError::UnsupportedLayout(LayoutStrategy::Default)
            ),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn refuses_an_append_tail() {
        let fixture = fixture().await;
        let quad = RdfParser::from_format(RdfFormat::NQuads)
            .for_slice(b"<http://ex/z> <http://ex/p> <http://ex/z> .\n")
            .next()
            .expect("one quad")
            .expect("valid N-Quads");
        let store = fixture.store.add_quad(quad).await.expect("quad appends");
        let error = VortexQuadStorage::from_store(store).await.unwrap_err();
        assert!(
            matches!(error, VortexStorageError::AppendTail(1)),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn opens_file_backed_and_in_memory_stores() {
        let fixture = fixture().await;
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("store.vortex");
        let bytes = fixture.store.to_bytes().await.expect("store serializes");
        tokio::fs::write(&path, bytes)
            .await
            .expect("store is written");
        let state = SessionContext::new().state();
        for mode in [VortexOpenMode::FileBacked, VortexOpenMode::InMemory] {
            let storage = VortexQuadStorage::open(&path, mode)
                .await
                .expect("store opens");
            let snapshot = storage.snapshot().await.expect("snapshot");
            assert_eq!(snapshot.len(&state).await.expect("len"), 6, "{mode:?}");
        }
    }

    #[tokio::test]
    async fn opens_an_empty_dictionary_store() {
        let store = VortexRdfStore::from_quads(
            stream::iter(raw_quads("")),
            LayoutStrategy::Dictionary,
            vec![],
        )
        .await
        .expect("empty store builds");
        let storage = VortexQuadStorage::from_store(store)
            .await
            .expect("empty store opens");
        let state = SessionContext::new().state();
        let snapshot = storage.snapshot().await.expect("snapshot");
        assert_eq!(snapshot.len(&state).await.expect("len"), 0);

        let fixture = fixture().await;
        let graphs = snapshot.named_graphs(&state).await.expect("graphs");
        assert_eq!(fixture.row_count(graphs).await, 0);
        let all = quad_pattern(
            ActiveGraph::AllGraphs,
            None,
            "?s",
            "?p",
            "?o",
            BlankNodeMatchingMode::Variable,
        );
        let plan = snapshot
            .scan_quad_pattern(&all, None, &state)
            .await
            .expect("scan plans");
        assert_eq!(fixture.row_count(plan).await, 0);
    }

    #[tokio::test]
    async fn encodes_as_int64_object_ids() {
        let storage = VortexQuadStorage::from_store(fixture().await.store.clone())
            .await
            .expect("storage opens");
        assert!(matches!(
            storage.encoding(),
            QuadStorageEncoding::ObjectId(e)
                if e.object_id_data_type() == ObjectIdDataType::Int64
        ));
        assert!(storage.object_id_mapping().is_some());
        let first = storage.snapshot().await.expect("snapshot");
        let second = storage.snapshot().await.expect("snapshot");
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[tokio::test]
    async fn scans_split_by_the_rows_per_partition() {
        use datafusion::prelude::SessionConfig;
        let fixture = fixture().await;
        let state = SessionContext::new_with_config(
            SessionConfig::new().with_target_partitions(4),
        )
        .state();
        let all = quad_pattern(
            ActiveGraph::AllGraphs,
            None,
            "?s",
            "?p",
            "?o",
            BlankNodeMatchingMode::Variable,
        );
        let storage = VortexQuadStorage::from_store(fixture.store.clone())
            .await
            .expect("storage opens");
        let partitions = async |storage: &VortexQuadStorage| {
            let snapshot = storage.snapshot().await.expect("snapshot");
            let plan = snapshot
                .scan_quad_pattern(&all, None, &state)
                .await
                .expect("scan plans");
            plan.properties().output_partitioning().partition_count()
        };
        // Six rows are far below the default of 65,536 rows per partition.
        assert_eq!(partitions(&storage).await, 1);
        let split = storage.with_min_rows_per_partition(NonZeroUsize::MIN);
        assert_eq!(partitions(&split).await, 4);
    }

    #[tokio::test]
    async fn refuses_transactions() {
        let storage = VortexQuadStorage::from_store(fixture().await.store.clone())
            .await
            .expect("storage opens");
        let state = SessionContext::new().state();
        let error = storage
            .begin_transaction(&state)
            .await
            .err()
            .expect("transactions are refused");
        assert!(error.to_string().contains("read-only"), "{error}");
    }
}
