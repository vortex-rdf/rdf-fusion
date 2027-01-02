//! The read-only snapshot of a vortex store: pattern scans, named graphs and the quad count.

use crate::VortexObjectIdDictionary;
use crate::error::VortexStorageError;
use crate::object_conditions::term_predicate;
use crate::pattern::resolve_pattern;
use crate::scan::{ScanOptions, VortexQuadScanExec};
use crate::statistics::MIN_ROWS_PER_PARTITION;
use async_trait::async_trait;
use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::datasource::{MemTable, TableProvider};
use datafusion::error::DataFusionError;
use datafusion::execution::SessionState;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::empty::EmptyExec;
use futures::StreamExt;
use rdf_fusion_common::quads::COL_GRAPH;
use rdf_fusion_common::{QuadPattern, StorageError};
use rdf_fusion_encoding::QuadStorageEncoding;
use rdf_fusion_extensions::storage::{ObjectCondition, QuadStorageSnapshot};
use rdf_fusion_logical::quad_pattern::compute_quad_pattern_schema;
use std::collections::BTreeSet;
use std::fmt::{Debug, Formatter};
use std::num::NonZeroUsize;
use std::sync::Arc;
use tokio::sync::OnceCell;
use vortex_rdf_core::{QuadColumn, TermPredicate, VortexRdfStore};

/// The rows of each chunk of the graph column that the named graphs are read from.
const GRAPH_CHUNK_ROWS: usize = 65_536;

/// A snapshot of a [`VortexQuadStorage`](crate::VortexQuadStorage): the (immutable) store itself.
#[derive(Clone)]
pub struct VortexQuadStorageSnapshot {
    store: VortexRdfStore,
    dictionary: Arc<VortexObjectIdDictionary>,
    encoding: QuadStorageEncoding,
    /// The sorted codes of the named graphs, computed on first use.
    named_graphs: Arc<OnceCell<ArrayRef>>,
    /// The fewest rows worth a scan partition of their own.
    min_rows_per_partition: NonZeroUsize,
}

impl Debug for VortexQuadStorageSnapshot {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexQuadStorageSnapshot")
            .field("dictionary_id", &self.dictionary.dictionary_id())
            .finish_non_exhaustive()
    }
}

impl VortexQuadStorageSnapshot {
    pub(crate) fn new(
        store: VortexRdfStore,
        dictionary: Arc<VortexObjectIdDictionary>,
        encoding: QuadStorageEncoding,
    ) -> Self {
        Self {
            store,
            dictionary,
            encoding,
            named_graphs: Arc::new(OnceCell::new()),
            min_rows_per_partition: MIN_ROWS_PER_PARTITION,
        }
    }

    /// The snapshot with scans split into partitions of at least `rows` rows.
    pub(crate) fn with_min_rows_per_partition(mut self, rows: NonZeroUsize) -> Self {
        self.min_rows_per_partition = rows;
        self
    }

    pub(crate) fn store(&self) -> &VortexRdfStore {
        &self.store
    }

    pub(crate) fn dictionary(&self) -> &Arc<VortexObjectIdDictionary> {
        &self.dictionary
    }

    pub(crate) fn encoding(&self) -> &QuadStorageEncoding {
        &self.encoding
    }

    /// The distinct graph codes, the default graph excluded, sorted.
    async fn compute_named_graphs(&self) -> Result<ArrayRef, VortexStorageError> {
        let default_graph = self.dictionary.default_graph_code();
        let mut codes = BTreeSet::new();
        let mut chunks = self.store.code_chunks(&[QuadColumn::G], GRAPH_CHUNK_ROWS)?;
        while let Some(chunk) = chunks.next().await {
            for column in chunk? {
                codes.extend(
                    column
                        .iter()
                        .copied()
                        .filter(|code| Some(*code) != default_graph),
                );
            }
        }
        Ok(Arc::new(Int64Array::from_iter_values(
            codes.into_iter().map(|code| code as i64),
        )))
    }
}

#[async_trait]
impl QuadStorageSnapshot for VortexQuadStorageSnapshot {
    async fn scan_quad_pattern(
        &self,
        pattern: &QuadPattern,
        projection: Option<Vec<usize>>,
        session_state: &SessionState,
    ) -> Result<Arc<dyn ExecutionPlan>, StorageError> {
        let schema = compute_quad_pattern_schema(pattern, &self.encoding);
        let schema: SchemaRef = match &projection {
            None => Arc::clone(schema.inner()),
            Some(projection) => Arc::new(
                schema
                    .as_arrow()
                    .project(projection)
                    .map_err(DataFusionError::from)?,
            ),
        };
        let Some(resolved) =
            resolve_pattern(pattern, projection.as_deref(), &self.dictionary).await?
        else {
            return Ok(Arc::new(EmptyExec::new(schema)));
        };
        let view = self
            .store
            .match_pattern(
                resolved.subject.as_ref(),
                resolved.predicate.as_ref(),
                resolved.object.as_ref(),
                resolved.graph.as_ref(),
            )
            .await
            .map_err(VortexStorageError::from)?;
        let scan = VortexQuadScanExec::try_new(
            pattern.clone(),
            view,
            resolved,
            schema,
            self.dictionary.dictionary_id(),
            ScanOptions {
                batch_size: session_state.config().batch_size(),
                target_partitions: session_state.config().target_partitions(),
                min_rows_per_partition: self.min_rows_per_partition,
            },
        )?;
        Ok(Arc::new(scan))
    }

    async fn narrow_scan(
        &self,
        scan: &Arc<dyn ExecutionPlan>,
        conditions: &[ObjectCondition],
    ) -> Result<Option<Arc<dyn ExecutionPlan>>, StorageError> {
        let Some(scan) = scan.downcast_ref::<VortexQuadScanExec>() else {
            return Ok(None);
        };
        let conditions = scan.conditions().iter().chain(conditions);
        let (conditions, predicates): (Vec<_>, Vec<_>) = conditions
            .filter_map(|condition| Some((condition.clone(), term_predicate(condition)?)))
            .unzip();
        if predicates.is_empty() {
            return Ok(None);
        }
        let predicate = TermPredicate::All(predicates);
        let keep = self.dictionary.keep_passing(&predicate).await?;
        Ok(Some(Arc::new(scan.narrowed(conditions, keep).await?)))
    }

    async fn named_graphs(
        &self,
        state: &SessionState,
    ) -> Result<Arc<dyn ExecutionPlan>, StorageError> {
        let graphs = self
            .named_graphs
            .get_or_try_init(|| self.compute_named_graphs())
            .await?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            COL_GRAPH,
            DataType::Int64,
            true,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(graphs)])
            .map_err(DataFusionError::from)?;
        let table = MemTable::try_new(schema, vec![vec![batch]])?;
        Ok(table.scan(state, None, &[], None).await?)
    }

    async fn len(&self, _state: &SessionState) -> Result<usize, StorageError> {
        let rows = self.store.view_statistics().rows;
        Ok(rows.exact.unwrap_or(rows.upper_bound))
    }
}

#[cfg(test)]
mod tests {
    use crate::test_util::{FIXTURE_STORES, Fixture, FixtureStore, quad_pattern};
    use datafusion::common::stats::Precision;
    use datafusion::physical_plan::{StatisticsArgs, StatisticsContext};
    use datafusion::prelude::SessionContext;
    use rdf_fusion_common::{
        ActiveGraph, BlankNodeMatchingMode, GraphName, NamedNode, QuadPattern,
    };
    use rdf_fusion_encoding::QuadStorageEncoding;
    use rdf_fusion_extensions::storage::QuadStorage;
    use rdf_fusion_logical::quad_pattern::compute_quad_pattern_schema;

    fn pattern(
        active_graph: ActiveGraph,
        g: Option<&str>,
        s: &str,
        p: &str,
        o: &str,
    ) -> QuadPattern {
        quad_pattern(active_graph, g, s, p, o, BlankNodeMatchingMode::Variable)
    }

    #[tokio::test]
    async fn named_graphs_exclude_the_default_graph() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let state = SessionContext::new().state();
            let snapshot = fixture.storage.snapshot().await.expect("snapshot");
            let graphs = snapshot.named_graphs(&state).await.expect("graphs");
            assert_eq!(
                fixture.rows(graphs).await,
                vec![
                    vec![Some("<http://ex/g1>".to_owned())],
                    vec![Some("<http://ex/g2>".to_owned())]
                ],
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn scan_schema_matches_the_pattern_schema() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let state = SessionContext::new().state();
        let snapshot = fixture.storage.snapshot().await.expect("snapshot");
        let pattern = pattern(
            ActiveGraph::AnyNamedGraph,
            Some("g"),
            "?s",
            "<http://ex/p>",
            "?o",
        );
        let encoding: QuadStorageEncoding = fixture.storage.encoding();
        let full = compute_quad_pattern_schema(&pattern, &encoding);
        let plan = snapshot
            .scan_quad_pattern(&pattern, None, &state)
            .await
            .expect("scan plans");
        assert_eq!(plan.schema().as_ref(), full.as_arrow());
        let plan = snapshot
            .scan_quad_pattern(&pattern, Some(vec![1]), &state)
            .await
            .expect("scan plans");
        assert_eq!(
            plan.schema().as_ref(),
            &full.as_arrow().project(&[1]).expect("projects")
        );
    }

    #[tokio::test]
    async fn unmatchable_patterns_plan_exact_zero() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            check_unmatchable(&fixture).await;
        }
    }

    async fn check_unmatchable(fixture: &Fixture) {
        let nope = GraphName::NamedNode(NamedNode::new_unchecked("http://ex/nope"));
        let patterns = [
            pattern(ActiveGraph::DefaultGraph, None, "\"x\"", "?p", "?o"),
            pattern(
                ActiveGraph::DefaultGraph,
                None,
                "<http://ex/nope>",
                "?p",
                "?o",
            ),
            pattern(ActiveGraph::Union(vec![nope]), None, "?s", "?p", "?o"),
        ];
        for pattern in patterns {
            let plan = fixture.scan(&pattern, None).await;
            let rows = StatisticsContext::new()
                .compute(plan.as_ref(), &StatisticsArgs::new())
                .expect("statistics")
                .num_rows;
            assert_eq!(rows, Precision::Exact(0), "{pattern:?}");
            assert_eq!(fixture.row_count(plan).await, 0, "{pattern:?}");
        }
    }
}
