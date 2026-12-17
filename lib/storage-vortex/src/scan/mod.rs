//! The scan leaf: a matched vortex-rdf view streamed as `Int64` id columns.

mod batches;
mod first_poll;
#[cfg(test)]
mod tests;

use crate::VortexStorageError;
use crate::dynamic_filters::contains_dynamic_filter;
use crate::pattern::ResolvedPattern;
use crate::statistics::{partition_count, partition_share, scan_statistics};
use batches::{ChunkBatches, timed};
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result as DFResult, Statistics, internal_err};
use datafusion::config::ConfigOptions;
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::coop::make_cooperative;
use datafusion::physical_plan::execution_plan::{
    Boundedness, EmissionType, SchedulingType, apply_expression_roots,
};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    SendableRecordBatchStream, StatisticsArgs,
};
use first_poll::{
    FirstPoll, KEEP_RANGE_CODES, KEEP_SET_CODES, KEEPS_APPLIED, KEEPS_SKIPPED,
    PreparedScan, WINDOW_APPLIED,
};
use futures::{Stream, StreamExt, TryStreamExt};
use rdf_fusion_common::QuadPattern;
use std::fmt::{Debug, Formatter};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::task::Poll;
use tokio::sync::OnceCell;
use vortex_rdf_core::{TermCode, ViewStatistics, VortexRdfError, VortexRdfStore};

/// The metric counting the rows read from vortex-rdf, before the residual equality checks.
const ROWS_READ: &str = "rows_read";
/// The metric timing the waits for vortex-rdf: the first poll's keeps, window and partitions,
/// and every code chunk.
const VORTEX_WAIT: &str = "vortex_wait";

/// How a scan reads its view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScanOptions {
    /// The most rows of one batch.
    pub batch_size: usize,
    /// The partitions to aim for (see [`partition_count`]).
    pub target_partitions: usize,
    /// The fewest rows worth a partition of their own.
    pub min_rows_per_partition: NonZeroUsize,
}

/// Scans the quads of a matched vortex-rdf view as `Int64` object ids.
///
/// The match (at planning) has bound the pattern's constants and, where it can, its graph. The
/// first poll of any partition narrows the view once, for all partitions:
/// - it keeps the active graphs the match could not express, and the codes that the dynamic
///   filters pushed into the scan (e.g., by a hash join) still admit; on a view an index
///   serves, vortex-rdf keeps the rows through the index, in its order, by the cheapest of a
///   search of the index's run, the kept subjects located in the subject-sorted base, or a pass
///   over the run;
/// - with a `fetch` and no residual equalities, it takes the view's first `fetch` rows;
/// - it cuts the view into contiguous partitions, in the view's order.
///
/// Each partition then streams the code columns it needs, in batches of `batch_size` rows:
/// - the ids are the view's code buffers, reinterpreted without a copy;
/// - the graph column's default graph code is NULL;
/// - repeated variables are checked on the codes, and the columns read only for these checks
///   are dropped;
/// - with a `fetch`, a partition stops once it has emitted `fetch` rows.
///
/// Scans declare no output ordering. The dynamic filters narrow the scan via keeps, and any
/// residual `hash_lookup` predicates are evaluated per batch; the scan still answers
/// `PushedDown::No` so the join checks exact equality.
#[derive(Clone)]
pub struct VortexQuadScanExec {
    /// The scanned pattern, as displayed.
    pattern: QuadPattern,
    /// The view the pattern's constants matched.
    view: VortexRdfStore,
    resolved: Arc<ResolvedPattern>,
    /// The code of the default graph, which is NULL in the graph column. `None` when no matched
    /// row can lie in the default graph (e.g., `GRAPH ?g`), so the graph ids get no null mask.
    default_graph: Option<TermCode>,
    schema: SchemaRef,
    options: ScanOptions,
    /// The id of the dictionary that the scan's ids are codes of.
    dictionary_id: u64,
    /// The view's statistics, taken at planning.
    view_statistics: ViewStatistics,
    /// The most rows the scan's consumer needs (a pushed-down `LIMIT`).
    fetch: Option<usize>,
    /// The number of partitions, at least one.
    partitions: usize,
    /// The dynamic filters pushed into the scan, read at the first poll.
    dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The view's partitions and residual batch filters, prepared by the first poll of any partition.
    first_poll: Arc<OnceCell<Arc<PreparedScan>>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl VortexQuadScanExec {
    /// A scan of `view`, the match of `resolved` for `pattern`, that emits `schema` (one field per
    /// output of `resolved`). Reads no rows: it only takes the view's statistics.
    pub(crate) fn try_new(
        pattern: QuadPattern,
        view: VortexRdfStore,
        resolved: ResolvedPattern,
        schema: SchemaRef,
        default_graph: Option<TermCode>,
        dictionary_id: u64,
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
        let partitions = partition_count(
            options.target_partitions,
            view_statistics.rows.upper_bound,
            options.min_rows_per_partition,
        );
        let properties = plan_properties(&schema, partitions);
        // Without a default-graph row there is nothing to make NULL, so no mask is built.
        let default_graph =
            default_graph.filter(|&code| resolved.may_match_default_graph(code));
        Ok(Self {
            pattern,
            view,
            resolved: Arc::new(resolved),
            default_graph,
            schema,
            options,
            dictionary_id,
            view_statistics,
            fetch: None,
            partitions,
            dynamic_filters: Vec::new(),
            first_poll: Arc::new(OnceCell::new()),
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// The index component of the store that serves the view, or `None` for the base.
    pub fn served_component(&self) -> Option<&'static str> {
        self.view_statistics.served_component
    }

    /// The scan in `partitions` partitions (at least one), not yet polled.
    pub(crate) fn with_partitions(&self, partitions: usize) -> Self {
        let partitions = partitions.max(1);
        Self {
            partitions,
            properties: Arc::new(plan_properties(&self.schema, partitions)),
            ..self.unpolled()
        }
    }

    /// A copy of the scan that has not run: its own first poll and metrics.
    fn unpolled(&self) -> Self {
        Self {
            first_poll: Arc::new(OnceCell::new()),
            metrics: ExecutionPlanMetricsSet::new(),
            ..self.clone()
        }
    }

    /// The statistics of `partition` (`None` for all), a fair share of the scan's.
    fn statistics_of(&self, partition: Option<usize>) -> DFResult<Arc<Statistics>> {
        let statistics = scan_statistics(
            &self.view_statistics,
            &self.schema,
            &self.resolved.outputs,
            self.emits_whole_view(),
        )
        .with_fetch(self.fetch, 0, 1)?;
        match partition {
            None => Ok(Arc::new(statistics)),
            Some(partition) if partition < self.partitions => {
                Ok(Arc::new(partition_share(&statistics, self.partitions)))
            }
            Some(partition) => internal_err!(
                "VortexQuadScanExec has {} partitions, but the statistics of partition {partition} were requested",
                self.partitions
            ),
        }
    }

    /// Whether the scan emits every row of its view: no residual equality drops rows, and no
    /// keep narrows the view at the first poll (neither a graph keep nor a dynamic filter's).
    fn emits_whole_view(&self) -> bool {
        self.resolved.equalities.is_empty()
            && self.resolved.graph_keep.is_none()
            && self.dynamic_filters.is_empty()
    }

    /// What the first poll needs, with the metrics of `partition`, which runs it if it is first.
    fn prepare_first_poll(&self, partition: usize, vortex_wait: Time) -> FirstPoll {
        let counter = |name| MetricBuilder::new(&self.metrics).counter(name, partition);
        FirstPoll {
            view: self.view.clone(),
            graph_keep: self.resolved.graph_keep.clone(),
            dynamic_filters: self.dynamic_filters.clone(),
            columns: self
                .resolved
                .outputs
                .iter()
                .map(|output| (output.name.clone(), output.column))
                .collect(),
            // The rows the residual checks drop are unknown before the read: then the
            // partitions stop after `fetch` rows instead.
            window: self.fetch.filter(|_| self.resolved.equalities.is_empty()),
            partitions: NonZeroUsize::new(self.partitions).unwrap_or(NonZeroUsize::MIN),
            keeps_applied: counter(KEEPS_APPLIED),
            keep_set_codes: counter(KEEP_SET_CODES),
            keep_range_codes: counter(KEEP_RANGE_CODES),
            keeps_skipped: counter(KEEPS_SKIPPED),
            window_applied: counter(WINDOW_APPLIED),
            vortex_wait,
            code_bounds: self.view_statistics.code_bounds,
        }
    }
}

/// The properties of a scan of `schema` in `partitions` partitions.
fn plan_properties(schema: &SchemaRef, partitions: usize) -> PlanProperties {
    PlanProperties::new(
        EquivalenceProperties::new(Arc::clone(schema)),
        Partitioning::UnknownPartitioning(partitions),
        EmissionType::Incremental,
        Boundedness::Bounded,
    )
    .with_scheduling_type(SchedulingType::Cooperative)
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
            .field("fetch", &self.fetch)
            .field("partitions", &self.partitions)
            .field("dynamic_filters", &self.dynamic_filters)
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
                    Some(exact) => write!(f, ", rows={exact} (exact)")?,
                    None => write!(f, ", rows={} (bound)", rows.upper_bound)?,
                }
                write!(f, ", partitions={}", self.partitions)?;
                if let Some(fetch) = self.fetch {
                    write!(f, ", fetch={fetch}")?;
                }
                if !self.dynamic_filters.is_empty() {
                    write!(f, ", dynamic_filters={}", self.dynamic_filters.len())?;
                }
                if t == DisplayFormatType::Verbose {
                    write!(
                        f,
                        ", generation={}, dictionary_id={}",
                        self.view_statistics.generation, self.dictionary_id
                    )?;
                }
                Ok(())
            }
            DisplayFormatType::TreeRender => {
                writeln!(f, "served={served}")?;
                writeln!(f, "partitions={}", self.partitions)?;
                if let Some(fetch) = self.fetch {
                    writeln!(f, "fetch={fetch}")?;
                }
                if !self.dynamic_filters.is_empty() {
                    writeln!(f, "dynamic_filters={}", self.dynamic_filters.len())?;
                }
                writeln!(f, "generation={}", self.view_statistics.generation)?;
                writeln!(f, "dictionary_id={}", self.dictionary_id)?;
                Ok(())
            }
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
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        apply_expression_roots(&self.dynamic_filters, f)
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn reset_state(self: Arc<Self>) -> DFResult<Arc<dyn ExecutionPlan>> {
        // The hash joins above clear their dynamic filters when they reset, and push new ones
        // when the plan is optimised again: the previous run's keeps do not apply.
        Ok(Arc::new(Self {
            dynamic_filters: Vec::new(),
            ..self.unpolled()
        }))
    }

    fn repartitioned(
        &self,
        target_partitions: usize,
        _config: &ConfigOptions,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let partitions = partition_count(
            target_partitions,
            self.view_statistics.rows.upper_bound,
            self.options.min_rows_per_partition,
        );
        Ok((partitions != self.partitions).then(|| {
            Arc::new(self.with_partitions(partitions)) as Arc<dyn ExecutionPlan>
        }))
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition >= self.partitions {
            return internal_err!(
                "VortexQuadScanExec has {} partitions, but partition {partition} was executed",
                self.partitions
            );
        }
        let vortex_wait =
            MetricBuilder::new(&self.metrics).subset_time(VORTEX_WAIT, partition);
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let first_poll = self.prepare_first_poll(partition, vortex_wait.clone());
        let shared_parts = Arc::clone(&self.first_poll);
        let read_columns = self.resolved.read_columns();
        let chunk_batches = ChunkBatches::new(
            Arc::clone(&self.schema),
            &self.resolved,
            &read_columns,
            self.default_graph,
            MetricBuilder::new(&self.metrics).counter(ROWS_READ, partition),
            baseline.elapsed_compute().clone(),
        );
        let batch_size = self.options.batch_size.max(1);

        // Nothing is read before the first poll, which every partition waits for.
        let batches = futures::stream::once(async move {
            let prepared = shared_parts
                .get_or_try_init(|| Box::pin(first_poll.run()))
                .await?;
            let chunks = match prepared.parts.get(partition) {
                // The view was cut into fewer pieces.
                None => futures::stream::empty().left_stream(),
                Some(part) => {
                    let chunks = part
                        .code_chunks(&read_columns, batch_size)
                        .map_err(vortex_error)?;
                    timed(chunks, vortex_wait).right_stream()
                }
            };
            let residual_filters = prepared.residual_filters.clone();
            Ok::<_, DataFusionError>(chunks.map(move |chunk| {
                chunk_batches.batch(chunk.map_err(vortex_error)?, &residual_filters)
            }))
        })
        .try_flatten()
        .try_filter(|batch| futures::future::ready(batch.num_rows() > 0));
        let mut batches = Box::pin(limited(batches, self.fetch));
        let batches = futures::stream::poll_fn(move |cx| {
            baseline.record_poll(batches.poll_next_unpin(cx))
        });

        let stream = RecordBatchStreamAdapter::new(Arc::clone(&self.schema), batches);
        Ok(make_cooperative(Box::pin(stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        Some(Arc::new(Self {
            fetch: limit,
            ..self.unpolled()
        }))
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> DFResult<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let parent_filters = child_pushdown_result.parent_filters;
        let filters = vec![PushedDown::No; parent_filters.len()];
        let dynamic_filters: Vec<_> = parent_filters
            .into_iter()
            .map(|parent_filter| parent_filter.filter)
            .filter(contains_dynamic_filter)
            .collect();
        let updated_node = (!dynamic_filters.is_empty()).then(|| {
            let mut scan = self.unpolled();
            scan.dynamic_filters.extend(dynamic_filters);
            Arc::new(scan) as Arc<dyn ExecutionPlan>
        });
        Ok(FilterPushdownPropagation {
            filters,
            updated_node,
        })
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

/// `batches`, ending once `fetch` rows have been emitted (the last batch sliced to fit).
fn limited(
    batches: impl Stream<Item = DFResult<RecordBatch>> + Send + 'static,
    fetch: Option<usize>,
) -> impl Stream<Item = DFResult<RecordBatch>> + Send + 'static {
    let mut remaining = fetch.unwrap_or(usize::MAX);
    let mut batches = Box::pin(batches);
    futures::stream::poll_fn(move |cx| {
        if remaining == 0 {
            return Poll::Ready(None);
        }
        batches.poll_next_unpin(cx).map_ok(|batch| {
            let batch = if batch.num_rows() > remaining {
                batch.slice(0, remaining)
            } else {
                batch
            };
            remaining -= batch.num_rows();
            batch
        })
    })
}

fn vortex_error(error: VortexRdfError) -> DataFusionError {
    VortexStorageError::from(error).into()
}
