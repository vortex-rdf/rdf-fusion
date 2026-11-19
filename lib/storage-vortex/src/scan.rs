//! The scan leaf: a matched vortex-rdf view streamed as `Int64` id columns.

use crate::VortexStorageError;
use crate::convert::{codes_to_ids, equality_mask, graph_codes_to_ids};
use crate::pattern::ResolvedPattern;
use crate::statistics::scan_statistics;
use datafusion::arrow::array::{ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions};
use datafusion::arrow::compute::filter_record_batch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::instant::Instant;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result as DFResult, Statistics, internal_err};
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::coop::make_cooperative;
use datafusion::physical_plan::execution_plan::{
    Boundedness, EmissionType, SchedulingType,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    SendableRecordBatchStream, StatisticsArgs,
};
use futures::{Stream, StreamExt, TryStreamExt};
use rdf_fusion_common::QuadPattern;
use std::fmt::{Debug, Formatter};
use std::sync::Arc;
use vortex_buffer::Buffer;
use vortex_rdf_core::{
    CodeChunkStream, QuadColumn, TermCode, ViewStatistics, VortexRdfError, VortexRdfStore,
};

/// The metric counting the rows read from vortex-rdf, before the residual equality checks.
const ROWS_READ: &str = "rows_read";
/// The metric timing the waits for vortex-rdf: the graph keep and every code chunk.
const VORTEX_WAIT: &str = "vortex_wait";

/// How a scan reads its view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScanOptions {
    /// The most rows of one batch.
    pub batch_size: usize,
}

/// Scans the quads of a matched vortex-rdf view as `Int64` object ids, in one partition.
///
/// The match (at planning) has bound the pattern's constants and, where it can, its graph. The
/// first poll narrows the view to the active graphs the match could not express (a `keep` on
/// the graph column). The scan then streams the code columns it needs, in batches of
/// `batch_size` rows:
/// - the ids are the view's code buffers, reinterpreted without a copy;
/// - the graph column's default graph code is NULL;
/// - repeated variables are checked on the codes, and the columns read only for these checks
///   are dropped.
pub struct VortexQuadScanExec {
    /// The scanned pattern, as displayed.
    pattern: QuadPattern,
    /// The view the pattern's constants matched.
    view: VortexRdfStore,
    resolved: Arc<ResolvedPattern>,
    /// The code of the default graph, which is NULL in the graph column.
    default_graph: Option<TermCode>,
    schema: SchemaRef,
    options: ScanOptions,
    /// The view's statistics, taken at planning.
    view_statistics: ViewStatistics,
    statistics: Arc<Statistics>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl VortexQuadScanExec {
    /// A scan of `view`, the match of `resolved` for `pattern`, that emits `schema` (one field per
    /// output of `resolved`). Reads no rows: it only takes the view's statistics.
    #[cfg_attr(not(test), allow(dead_code))] // until the storage snapshot plans scans
    pub(crate) fn try_new(
        pattern: QuadPattern,
        view: VortexRdfStore,
        resolved: ResolvedPattern,
        schema: SchemaRef,
        default_graph: Option<TermCode>,
        options: ScanOptions,
    ) -> Result<Self, VortexStorageError> {
        debug_assert!(
            schema
                .fields()
                .iter()
                .map(|field| field.name().as_str())
                .eq(resolved.outputs.iter().map(|output| output.name.as_str())),
            "the schema has one field per output column, named after its variable"
        );
        let view_statistics = view.view_statistics()?;
        let statistics = Arc::new(scan_statistics(
            &view_statistics,
            &schema,
            &resolved.outputs,
        ));
        let properties = PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        )
        .with_scheduling_type(SchedulingType::Cooperative);
        Ok(Self {
            pattern,
            view,
            resolved: Arc::new(resolved),
            default_graph,
            schema,
            options,
            view_statistics,
            statistics,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// The index component of the store that serves the view, or `None` for the base.
    pub fn served_component(&self) -> Option<&'static str> {
        self.view_statistics.served_component
    }

    /// The statistics of `partition` (`None` for all); the scan's only partition has them all.
    fn statistics_of(&self, partition: Option<usize>) -> DFResult<Arc<Statistics>> {
        match partition {
            None | Some(0) => Ok(Arc::clone(&self.statistics)),
            Some(partition) => internal_err!(
                "VortexQuadScanExec has a single partition, but partition {partition} was requested"
            ),
        }
    }
}

// By hand, as the view has no `Debug`.
impl Debug for VortexQuadScanExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexQuadScanExec")
            .field("pattern", &self.pattern)
            .field("resolved", &self.resolved)
            .field("default_graph", &self.default_graph)
            .field("options", &self.options)
            .field("view_statistics", &self.view_statistics)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for VortexQuadScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        let served = self.served_component().unwrap_or("base");
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "VortexQuadScanExec:")?;
                write!(f, " active_graph={}", self.pattern.active_graph)?;
                if let Some(var) = &self.pattern.graph_variable {
                    write!(f, ", graph_variable={var}")?;
                }
                write!(f, ", triple_pattern=[{}]", self.pattern.triple_pattern)?;
                write!(f, ", blank_node_mode={}", self.pattern.blank_node_mode)?;
                write!(f, ", served={served}")?;
                let rows = self.view_statistics.rows;
                match rows.exact {
                    Some(exact) => write!(f, ", rows={exact} (exact)"),
                    None => write!(f, ", rows={} (bound)", rows.upper_bound),
                }
            }
            DisplayFormatType::TreeRender => writeln!(f, "served={served}"),
        }
    }
}

impl ExecutionPlan for VortexQuadScanExec {
    fn name(&self) -> &str {
        "VortexQuadScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!(
                "VortexQuadScanExec has a single partition, but partition {partition} was executed"
            );
        }
        let vortex_wait =
            MetricBuilder::new(&self.metrics).subset_time(VORTEX_WAIT, partition);
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let read_columns = self.resolved.read_columns();
        let chunk_batches = ChunkBatches::new(
            Arc::clone(&self.schema),
            &self.resolved,
            &read_columns,
            self.default_graph,
            MetricBuilder::new(&self.metrics).counter(ROWS_READ, partition),
            baseline.elapsed_compute().clone(),
        );
        let view = self.view.clone();
        let resolved = Arc::clone(&self.resolved);
        let batch_size = self.options.batch_size.max(1);

        // Nothing is read before the first poll.
        let batches = futures::stream::once(async move {
            let view = match &resolved.graph_keep {
                None => view,
                Some(keep) => {
                    let asked = Instant::now();
                    let kept = view.keep(QuadColumn::G, keep).await;
                    vortex_wait.add_elapsed(asked);
                    kept.map_err(vortex_error)?
                }
            };
            let chunks = view
                .code_chunks(&read_columns, batch_size)
                .map_err(vortex_error)?;
            Ok::<_, DataFusionError>(
                timed(chunks, vortex_wait)
                    .map(move |chunk| chunk_batches.batch(chunk.map_err(vortex_error)?)),
            )
        })
        .try_flatten()
        .try_filter(|batch| futures::future::ready(batch.num_rows() > 0));
        let mut batches = Box::pin(batches);
        let batches = futures::stream::poll_fn(move |cx| {
            baseline.record_poll(batches.poll_next_unpin(cx))
        });

        let stream = RecordBatchStreamAdapter::new(Arc::clone(&self.schema), batches);
        Ok(make_cooperative(Box::pin(stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn partition_statistics(
        &self,
        partition: Option<usize>,
    ) -> DFResult<Arc<Statistics>> {
        self.statistics_of(partition)
    }

    fn statistics_from_inputs(
        &self,
        _input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> DFResult<Arc<Statistics>> {
        self.statistics_of(args.partition())
    }
}

/// Turns the code chunks of a scan's read columns into batches of its schema.
struct ChunkBatches {
    schema: SchemaRef,
    /// Per output column: its position among the read columns, and whether it is the graph.
    outputs: Vec<(usize, bool)>,
    /// The residual equalities, as pairs of positions among the read columns.
    equalities: Vec<(usize, usize)>,
    default_graph: Option<TermCode>,
    rows_read: Count,
    elapsed_compute: Time,
}

impl ChunkBatches {
    fn new(
        schema: SchemaRef,
        resolved: &ResolvedPattern,
        read_columns: &[QuadColumn],
        default_graph: Option<TermCode>,
        rows_read: Count,
        elapsed_compute: Time,
    ) -> Self {
        let position = |column: QuadColumn| {
            read_columns
                .iter()
                .position(|read| *read == column)
                .expect("the read columns hold every output and equality column")
        };
        Self {
            schema,
            outputs: resolved
                .outputs
                .iter()
                .map(|output| (position(output.column), output.column == QuadColumn::G))
                .collect(),
            equalities: resolved
                .equalities
                .iter()
                .map(|&(left, right)| (position(left), position(right)))
                .collect(),
            default_graph,
            rows_read,
            elapsed_compute,
        }
    }

    /// The batch of `chunk`, which holds one buffer per read column.
    fn batch(&self, chunk: Vec<Buffer<TermCode>>) -> DFResult<RecordBatch> {
        let rows = chunk.first().map_or(0, Buffer::len);
        self.rows_read.add(rows);
        let _timer = self.elapsed_compute.timer();

        let mask = equality_mask(&chunk, &self.equalities);
        // Cloning a buffer shares its bytes, so the ids still reuse them.
        let columns = self
            .outputs
            .iter()
            .map(|&(position, is_graph)| {
                let codes = chunk[position].clone();
                let ids = if is_graph {
                    graph_codes_to_ids(codes, self.default_graph)
                } else {
                    codes_to_ids(codes)
                };
                Arc::new(ids) as ArrayRef
            })
            .collect();
        // The row count is needed when no column is emitted (e.g., for `COUNT(*)`).
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &options,
        )?;
        Ok(match mask {
            None => batch,
            Some(mask) => filter_record_batch(&batch, &BooleanArray::new(mask, None))?,
        })
    }
}

/// `chunks`, adding to `wait` the time from asking for each chunk until it is there.
fn timed(
    mut chunks: CodeChunkStream,
    wait: Time,
) -> impl Stream<Item = vortex_rdf_core::Result<Vec<Buffer<TermCode>>>> + Send {
    let mut asked: Option<Instant> = None;
    futures::stream::poll_fn(move |cx| {
        let start = *asked.get_or_insert_with(Instant::now);
        let poll = chunks.poll_next_unpin(cx);
        if poll.is_ready() {
            wait.add_elapsed(start);
            asked = None;
        }
        poll
    })
}

fn vortex_error(error: VortexRdfError) -> DataFusionError {
    VortexStorageError::from(error).into()
}

#[cfg(test)]
mod tests {
    use crate::test_util::{FIXTURE_STORES, Fixture, FixtureStore, quad_pattern};
    use datafusion::common::stats::Precision;
    use datafusion::physical_plan::{
        ExecutionPlan, StatisticsArgs, StatisticsContext, displayable,
    };
    use rdf_fusion_common::{
        ActiveGraph, BlankNodeMatchingMode, GraphName, NamedNode, QuadPattern,
    };
    use std::sync::Arc;

    const A: &str = "<http://ex/a>";
    const B: &str = "<http://ex/b>";
    const C: &str = "<http://ex/c>";
    const D: &str = "<http://ex/d>";
    const P: &str = "<http://ex/p>";
    const Q: &str = "<http://ex/q>";
    const G1: &str = "<http://ex/g1>";
    const G2: &str = "<http://ex/g2>";
    const B1: &str = "_:b1";
    const INT_01: &str = "\"01\"^^<http://www.w3.org/2001/XMLSchema#integer>";
    const INT_1: &str = "\"1\"^^<http://www.w3.org/2001/XMLSchema#integer>";
    const X_EN: &str = "\"x\"@en";

    /// The pattern `s p o` over `active_graph` ("?x" is a variable).
    fn pattern(
        active_graph: ActiveGraph,
        graph_variable: Option<&str>,
        s: &str,
        p: &str,
        o: &str,
    ) -> QuadPattern {
        quad_pattern(
            active_graph,
            graph_variable,
            s,
            p,
            o,
            BlankNodeMatchingMode::Variable,
        )
    }

    /// The pattern `s p o` over the default graph.
    fn default_graph(s: &str, p: &str, o: &str) -> QuadPattern {
        pattern(ActiveGraph::DefaultGraph, None, s, p, o)
    }

    /// Rows of spellings, as `Fixture::rows` returns them: sorted.
    fn spelled(rows: &[&[&str]]) -> Vec<Vec<Option<String>>> {
        let mut rows: Vec<Vec<Option<String>>> = rows
            .iter()
            .map(|row| row.iter().map(|term| Some((*term).to_owned())).collect())
            .collect();
        rows.sort();
        rows
    }

    async fn rows_of(
        fixture: &Fixture,
        pattern: &QuadPattern,
    ) -> Vec<Vec<Option<String>>> {
        fixture.rows(fixture.scan(pattern, None).await).await
    }

    fn num_rows(plan: &Arc<dyn ExecutionPlan>) -> Precision<usize> {
        StatisticsContext::new()
            .compute(plan.as_ref(), &StatisticsArgs::new())
            .expect("statistics")
            .num_rows
    }

    #[tokio::test]
    async fn scans_constants_in_each_position() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            assert_eq!(
                rows_of(&fixture, &default_graph("?s", P, "?o")).await,
                spelled(&[&[A, B], &[A, INT_01], &[B1, C]]),
                "{kind:?}"
            );
            assert_eq!(
                rows_of(&fixture, &default_graph(A, "?p", "?o")).await,
                spelled(&[&[P, B], &[P, INT_01], &[Q, A]]),
                "{kind:?}"
            );
            assert_eq!(
                rows_of(&fixture, &default_graph("?s", "?p", A)).await,
                spelled(&[&[A, Q]]),
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn lexical_forms_match_exactly() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            assert_eq!(
                rows_of(&fixture, &default_graph("?s", P, INT_1)).await,
                spelled(&[]),
                "{kind:?}"
            );
            assert_eq!(
                rows_of(&fixture, &default_graph("?s", P, INT_01)).await,
                spelled(&[&[A]]),
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn repeated_variables_filter_rows() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let pattern = default_graph("?x", "?p", "?x");
            let plan = fixture.scan(&pattern, None).await;
            assert_eq!(
                fixture.rows(Arc::clone(&plan)).await,
                spelled(&[&[A, Q]]),
                "{kind:?}"
            );
            // The residual check runs after the read: all four default-graph rows are read.
            let metrics = plan.metrics().expect("metrics");
            let rows_read = metrics.sum_by_name("rows_read").map(|v| v.as_usize());
            assert_eq!(rows_read, Some(4), "{kind:?}");
            assert_eq!(metrics.output_rows(), Some(1), "{kind:?}");
            // Without columns, the check still drops rows.
            let count = fixture.scan(&pattern, Some(vec![])).await;
            assert_eq!(fixture.row_count(count).await, 1, "{kind:?}");
        }
    }

    #[tokio::test]
    async fn named_graphs_and_unions() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let named = pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o");
            assert_eq!(
                rows_of(&fixture, &named).await,
                spelled(&[&[G1, C, P, A], &[G2, D, P, X_EN]]),
                "{kind:?}"
            );
            let g1 = GraphName::NamedNode(NamedNode::new_unchecked("http://ex/g1"));
            let union = ActiveGraph::Union(vec![g1, GraphName::DefaultGraph]);
            assert_eq!(
                rows_of(&fixture, &pattern(union, None, "?s", P, "?o")).await,
                spelled(&[&[A, B], &[A, INT_01], &[B1, C], &[C, A]]),
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn without_a_default_graph_code_zero_is_a_graph() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::from_nquads(
                "<http://ex/a> <http://ex/p> <http://ex/b> <http://ex/a> .\n",
                kind,
                vec![],
            )
            .await;
            assert_eq!(fixture.dictionary.default_graph_code(), None, "{kind:?}");
            assert_eq!(fixture.code(A).await, 0, "{kind:?}");
            let named = pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o");
            assert_eq!(
                rows_of(&fixture, &named).await,
                spelled(&[&[A, A, P, B]]),
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn empty_projection_counts_rows() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let plan = fixture
                .scan(&default_graph("?s", "?p", "?o"), Some(vec![]))
                .await;
            assert!(plan.schema().fields().is_empty(), "{kind:?}");
            assert_eq!(fixture.row_count(plan).await, 4, "{kind:?}");
        }
    }

    #[tokio::test]
    async fn statistics_are_inexact_unless_empty() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let rows = num_rows(&fixture.scan(&default_graph("?s", P, "?o"), None).await);
            match kind {
                FixtureStore::Resident => assert_eq!(rows, Precision::Inexact(3)),
                // A file view may only know a bound: its filter is still to be run.
                FixtureStore::Mapped => assert!(
                    matches!(rows, Precision::Inexact(n) if (3..=6).contains(&n)),
                    "{rows:?}"
                ),
            }
            let empty =
                num_rows(&fixture.scan(&default_graph(B, "?p", "?o"), None).await);
            assert_eq!(empty, Precision::Exact(0), "{kind:?}");
        }
    }

    #[tokio::test]
    async fn explain_names_the_served_access_path() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let plan = fixture.scan(&default_graph(A, "?p", "?o"), None).await;
            let line = displayable(plan.as_ref()).one_line().to_string();
            assert!(line.starts_with("VortexQuadScanExec: "), "{kind:?}: {line}");
            assert!(line.contains("served=base"), "{kind:?}: {line}");
        }
    }
}
