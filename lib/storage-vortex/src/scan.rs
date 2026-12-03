//! The scan leaf: a matched vortex-rdf view streamed as `Int64` id columns.

use crate::VortexStorageError;
use crate::convert::{codes_to_ids, equality_mask, graph_codes_to_ids};
use crate::dynamic_filters::{contains_dynamic_filter, keeps_from_dynamic_filters};
use crate::ordering::{declare_order_enabled, declared_ordering};
use crate::pattern::ResolvedPattern;
use crate::statistics::{
    limit_statistics, partition_count, partition_share, scan_statistics,
};
use datafusion::arrow::array::{ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions};
use datafusion::arrow::compute::filter_record_batch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::instant::Instant;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Result as DFResult, Statistics, exec_err, internal_err};
use datafusion::config::ConfigOptions;
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{
    EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr,
};
use datafusion::physical_plan::coop::make_cooperative;
use datafusion::physical_plan::execution_plan::{
    Boundedness, EmissionType, SchedulingType, apply_expression_roots,
};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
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
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::task::Poll;
use tokio::sync::OnceCell;
use vortex_buffer::Buffer;
use vortex_rdf_core::{
    CodeChunkStream, Keep, QuadColumn, SortOrder, TermCode, ViewStatistics,
    VortexRdfError, VortexRdfStore,
};

/// The metric counting the rows read from vortex-rdf, before the residual equality checks.
const ROWS_READ: &str = "rows_read";
/// The metric timing the waits for vortex-rdf: the first poll's keeps, window and partitions,
/// and every code chunk.
const VORTEX_WAIT: &str = "vortex_wait";
/// The metric counting the keeps of the first poll: the graph's and the dynamic filters'.
const KEEPS_APPLIED: &str = "keeps_applied";
/// The metric counting the codes of the first poll's set keeps.
const KEEP_SET_CODES: &str = "keep_set_codes";
/// The metric summing the widths (`hi - lo`, saturating) of the first poll's range keeps.
const KEEP_RANGE_CODES: &str = "keep_range_codes";
/// The metric counting the keeps of the first poll that were skipped, as they prune nothing.
const KEEPS_SKIPPED: &str = "keeps_skipped";
/// The metric counting the windows of the first poll (one at most).
const WINDOW_APPLIED: &str = "window_applied";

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
///   filters pushed into the scan (e.g., by a hash join) still admit;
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
/// When the view's order is known, every partition declares it (see `declared_ordering`); an
/// index's order (`Posg`, `Ospg`) only for a file-backed view.
/// The dynamic filters only narrow the scan: they are never evaluated, so the scan answers
/// `PushedDown::No` for them.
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
    statistics: Arc<Statistics>,
    /// The order of the rows of every partition.
    ordering: Option<LexOrdering>,
    /// The most rows the scan's consumer needs (a pushed-down `LIMIT`).
    fetch: Option<usize>,
    /// The number of partitions, at least one.
    partitions: usize,
    /// The dynamic filters pushed into the scan, read at the first poll.
    dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The view's partitions, cut by the first poll of any partition.
    first_poll: Arc<OnceCell<Arc<[VortexRdfStore]>>>,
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
        let statistics = Arc::new(scan_statistics(
            &view_statistics,
            &schema,
            &resolved.outputs,
        ));
        // The order is declared now, but the keeps run at the first poll. A keep may read an
        // in-memory view an index serves in base order (see `ensure_order`): that still holds
        // `Spog`, but not the index's order, which is only declared for a file-backed view.
        let order = view_statistics
            .sort_order
            .filter(|order| *order == SortOrder::Spog || view_statistics.file_backed);
        let ordering =
            declared_ordering(order, &resolved, &schema, declare_order_enabled());
        let partitions = partition_count(
            options.target_partitions,
            view_statistics.rows.upper_bound,
            options.min_rows_per_partition,
        );
        let properties = plan_properties(&schema, ordering.as_ref(), partitions);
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
            statistics,
            ordering,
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
            properties: Arc::new(plan_properties(
                &self.schema,
                self.ordering.as_ref(),
                partitions,
            )),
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
        let statistics = match self.fetch {
            Some(fetch) => Arc::new(limit_statistics(
                &self.statistics,
                fetch,
                self.schema.fields().len() * size_of::<i64>(),
            )),
            None => Arc::clone(&self.statistics),
        };
        match partition {
            None => Ok(statistics),
            Some(partition) if partition < self.partitions => {
                Ok(Arc::new(partition_share(&statistics, self.partitions)))
            }
            Some(partition) => internal_err!(
                "VortexQuadScanExec has {} partitions, but the statistics of partition {partition} were requested",
                self.partitions
            ),
        }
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
            declared_from: self.ordering.as_ref().and(self.view_statistics.sort_order),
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

/// The properties of a scan of `schema` in `partitions` partitions, each in `ordering`.
fn plan_properties(
    schema: &SchemaRef,
    ordering: Option<&LexOrdering>,
    partitions: usize,
) -> PlanProperties {
    let equivalences = match ordering {
        Some(ordering) => EquivalenceProperties::new_with_orderings(
            Arc::clone(schema),
            [ordering.clone()],
        ),
        None => EquivalenceProperties::new(Arc::clone(schema)),
    };
    PlanProperties::new(
        equivalences,
        Partitioning::UnknownPartitioning(partitions),
        EmissionType::Incremental,
        Boundedness::Bounded,
    )
    .with_scheduling_type(SchedulingType::Cooperative)
}

/// What the first poll of a scan needs to narrow and cut its view for all partitions.
struct FirstPoll {
    view: VortexRdfStore,
    graph_keep: Option<Keep>,
    dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The quad column of each output field, by name.
    columns: HashMap<String, QuadColumn>,
    /// The rows to take from the start of the view, if any.
    window: Option<usize>,
    partitions: NonZeroUsize,
    /// The view's order at planning, when the scan declared an ordering from it.
    declared_from: Option<SortOrder>,
    keeps_applied: Count,
    keep_set_codes: Count,
    keep_range_codes: Count,
    keeps_skipped: Count,
    window_applied: Count,
    vortex_wait: Time,
    /// The view's code bounds at planning, per quad column.
    code_bounds: [Option<(TermCode, TermCode)>; 4],
}

impl FirstPoll {
    /// The view, narrowed and cut into at most `partitions` pieces.
    async fn run(self) -> DFResult<Arc<[VortexRdfStore]>> {
        // In column order, the graph's last: a keep on the subject, which a store sorted by
        // subject locates without a read, narrows first.
        let mut keeps = keeps_from_dynamic_filters(&self.dynamic_filters, &self.columns)?;
        keeps.extend(self.graph_keep.map(|keep| (QuadColumn::G, keep)));

        // A range that covers all the codes of its column admits every row: reading the column
        // to apply it would prune nothing. Skipping a keep is always safe, as keeps only prune.
        let before = keeps.len();
        keeps.retain(|(column, keep)| {
            !covers_bounds(keep, self.code_bounds[*column as usize])
        });
        self.keeps_skipped.add(before - keeps.len());

        let mut view = self.view;
        if !keeps.is_empty() {
            self.keeps_applied.add(keeps.len());
            self.keep_set_codes.add(
                keeps
                    .iter()
                    .map(|(_, keep)| match keep {
                        Keep::Set(codes) => codes.len(),
                        Keep::Range(..) => 0,
                    })
                    .sum(),
            );
            self.keep_range_codes.add(
                keeps
                    .iter()
                    .map(|(_, keep)| match keep {
                        Keep::Set(_) => 0,
                        Keep::Range(lo, hi) => hi.saturating_sub(*lo) as usize,
                    })
                    .fold(0, usize::saturating_add),
            );
            view = waited(&self.vortex_wait, view.keep_many(&keeps)).await?;
        }
        if let Some(limit) = self.window {
            self.window_applied.add(1);
            view = waited(&self.vortex_wait, view.window(0, limit)).await?;
        }
        let parts = waited(&self.vortex_wait, view.partitions(self.partitions)).await?;
        if let Some(order) = self.declared_from {
            ensure_order(&parts, order)?;
        }
        Ok(parts.into())
    }
}

/// Whether `keep` is a range that holds every code in `bounds` (the known bounds of its column).
fn covers_bounds(keep: &Keep, bounds: Option<(TermCode, TermCode)>) -> bool {
    match (keep, bounds) {
        (Keep::Range(lo, hi), Some((min, max))) => lo <= &min && &max < hi,
        _ => false,
    }
}

/// Fails unless every part of more than one row still reads in `order`, which the scan declared
/// its ordering from at planning.
///
/// Keeps, windows and partitions keep a view's order, but for one case vortex-rdf documents: an
/// in-memory view an index serves, whose kept column neither the base's code cache nor the
/// index's probes read, is kept in base order. Its rows must not be emitted as ordered. As the
/// scan declares no index order for an in-memory view, this is a safety net.
fn ensure_order(parts: &[VortexRdfStore], order: SortOrder) -> DFResult<()> {
    for part in parts {
        let statistics = part.view_statistics().map_err(vortex_error)?;
        if statistics.rows.upper_bound > 1 && statistics.sort_order != Some(order) {
            return exec_err!(
                "VortexQuadScanExec declared its rows in {order:?} order, but vortex-rdf reads \
                 them in {:?} order; set RDF_FUSION_VORTEX_DECLARE_ORDER=0 to declare no order",
                statistics.sort_order
            );
        }
    }
    Ok(())
}

/// The output of `future`, adding the time until it is there to `wait`.
async fn waited<T>(
    wait: &Time,
    future: impl Future<Output = vortex_rdf_core::Result<T>>,
) -> DFResult<T> {
    let asked = Instant::now();
    let output = future.await;
    wait.add_elapsed(asked);
    output.map_err(vortex_error)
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
            .field("ordering", &self.ordering)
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
                if let Some(ordering) = &self.ordering {
                    write!(f, ", order=[{ordering}]")?;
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
                if let Some(ordering) = &self.ordering {
                    writeln!(f, "order=[{ordering}]")?;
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
            let parts = shared_parts.get_or_try_init(|| first_poll.run()).await?;
            let chunks = match parts.get(partition) {
                // The view was cut into fewer pieces.
                None => futures::stream::empty().left_stream(),
                Some(part) => {
                    let chunks = part
                        .code_chunks(&read_columns, batch_size)
                        .map_err(vortex_error)?;
                    timed(chunks, vortex_wait).right_stream()
                }
            };
            Ok::<_, DataFusionError>(
                chunks
                    .map(move |chunk| chunk_batches.batch(chunk.map_err(vortex_error)?)),
            )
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

#[cfg(test)]
mod tests {
    use super::VortexQuadScanExec;
    use crate::ordering::{declare_order_enabled, declared_ordering};
    use crate::test_util::{
        FIXTURE_STORES, Fixture, FixtureStore, generated_nquads, partition_batches,
        quad_pattern,
    };
    use datafusion::arrow::array::{Array, AsArray, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use datafusion::common::stats::Precision;
    use datafusion::config::ConfigOptions;
    use datafusion::execution::TaskContext;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::{
        BinaryExpr, CaseExpr, Column, DynamicFilterPhysicalExpr, in_list, lit,
    };
    use datafusion::physical_plan::filter_pushdown::{
        ChildFilterPushdownResult, ChildPushdownResult, FilterPushdownPhase, PushedDown,
    };
    use datafusion::physical_plan::{
        ExecutionPlan, StatisticsArgs, StatisticsContext, collect, displayable,
    };
    use rdf_fusion_common::{
        ActiveGraph, BlankNodeMatchingMode, GraphName, NamedNode, QuadPattern,
    };
    use std::sync::Arc;
    use vortex_rdf_core::{IndexType, QuadColumn, SortOrder};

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
        partition_num_rows(plan, None)
    }

    fn partition_num_rows(
        plan: &Arc<dyn ExecutionPlan>,
        partition: Option<usize>,
    ) -> Precision<usize> {
        StatisticsContext::new()
            .compute(
                plan.as_ref(),
                &StatisticsArgs::new().with_partition(partition),
            )
            .expect("statistics")
            .num_rows
    }

    /// 10,000 default-graph quads over three predicates (see `generated_nquads`), with the
    /// secondary indexes, file-backed.
    async fn generated() -> Fixture {
        Fixture::from_nquads(
            &generated_nquads(10_000),
            FixtureStore::FileBacked,
            vec![IndexType::SecondaryByCopy],
        )
        .await
    }

    /// The spelling of `<http://ex/{name}>`.
    fn ex(name: &str) -> Option<String> {
        Some(format!("<http://ex/{name}>"))
    }

    fn scan_of(plan: &Arc<dyn ExecutionPlan>) -> &VortexQuadScanExec {
        plan.downcast_ref::<VortexQuadScanExec>()
            .expect("a vortex quad scan")
    }

    /// The scan `plan`, cut into `partitions` partitions.
    fn partitioned(
        plan: &Arc<dyn ExecutionPlan>,
        partitions: usize,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(scan_of(plan).with_partitions(partitions))
    }

    /// A dynamic filter over `columns` whose current value is `expr`.
    fn dynamic(
        columns: Vec<Arc<dyn PhysicalExpr>>,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        let filter = DynamicFilterPhysicalExpr::new(columns, lit(true));
        filter.update(expr).expect("the filter updates");
        Arc::new(filter)
    }

    /// `plan` after a parent pushed `filters` into it, as the filter pushdown rule does.
    fn pushed(
        plan: &Arc<dyn ExecutionPlan>,
        filters: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Arc<dyn ExecutionPlan> {
        let result = ChildPushdownResult {
            parent_filters: filters
                .into_iter()
                .map(|filter| ChildFilterPushdownResult {
                    filter,
                    child_results: vec![],
                })
                .collect(),
            self_filters: vec![],
        };
        let propagation = plan
            .handle_child_pushdown_result(
                FilterPushdownPhase::Post,
                result,
                &ConfigOptions::default(),
            )
            .expect("the filters push down");
        assert!(
            propagation
                .filters
                .iter()
                .all(|filter| matches!(filter, PushedDown::No)),
            "the scan never evaluates the filters itself"
        );
        propagation
            .updated_node
            .expect("the scan takes the dynamic filters")
    }

    fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> Option<usize> {
        plan.metrics()
            .expect("metrics")
            .sum_by_name(name)
            .map(|value| value.as_usize())
    }

    /// Per row of `batches`, its ids in `columns`.
    fn ids(batches: &[RecordBatch], columns: &[usize]) -> Vec<Vec<i64>> {
        let mut rows = Vec::new();
        for batch in batches {
            let ids: Vec<_> = columns
                .iter()
                .map(|&column| batch.column(column).as_primitive::<Int64Type>())
                .collect();
            for row in 0..batch.num_rows() {
                rows.push(ids.iter().map(|ids| ids.value(row)).collect());
            }
        }
        rows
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

    /// For `GRAPH ?g { ?s ?p ?o }` over `active_graph`: how many batches carry a null mask on
    /// the graph column, and how many graph ids are NULL.
    async fn graph_nulls(fixture: &Fixture, active_graph: ActiveGraph) -> (usize, usize) {
        let plan = fixture
            .scan(&pattern(active_graph, Some("g"), "?s", "?p", "?o"), None)
            .await;
        let batches = collect(plan, Arc::new(TaskContext::default()))
            .await
            .expect("the scan runs");
        let graphs = || batches.iter().map(|batch| batch.column(0));
        (
            graphs().filter(|ids| ids.nulls().is_some()).count(),
            graphs().map(|ids| ids.null_count()).sum(),
        )
    }

    #[tokio::test]
    async fn graph_ids_get_a_null_mask_only_where_the_default_graph_can_match() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            // `GRAPH ?g` ranges over the named graphs only: no row can be the default graph.
            assert_eq!(
                graph_nulls(&fixture, ActiveGraph::AnyNamedGraph).await,
                (0, 0),
                "{kind:?}"
            );
            // Over all graphs, or a union that holds the default graph, its four quads still
            // come out NULL.
            let g1 = GraphName::NamedNode(NamedNode::new_unchecked("http://ex/g1"));
            let union = ActiveGraph::Union(vec![g1, GraphName::DefaultGraph]);
            for active_graph in [ActiveGraph::AllGraphs, union] {
                let (masks, nulls) = graph_nulls(&fixture, active_graph).await;
                assert!(masks > 0, "{kind:?}");
                assert_eq!(nulls, 4, "{kind:?}");
            }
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
                // A file-backed view may only know a bound: its filter is still to be run.
                FixtureStore::FileBacked => assert!(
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

    #[tokio::test]
    async fn fetch_limits_rows() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
            for (fetch, rows) in [(2, 2), (0, 0), (100, 4)] {
                let limited = plan
                    .with_fetch(Some(fetch))
                    .expect("the scan takes a fetch");
                assert_eq!(limited.fetch(), Some(fetch), "{kind:?}");
                assert_eq!(
                    fixture.row_count(Arc::clone(&limited)).await,
                    rows,
                    "{kind:?}: fetch {fetch}"
                );
                if fetch > 0 {
                    assert_eq!(metric(&limited, "window_applied"), Some(1), "{kind:?}");
                }
            }
            // The first rows read fail the residual check, so the scan takes no window: it
            // stops once it has emitted the row.
            let repeated = fixture.scan(&default_graph("?x", "?p", "?x"), None).await;
            let limited = repeated
                .with_fetch(Some(1))
                .expect("the scan takes a fetch");
            assert_eq!(
                fixture.rows(Arc::clone(&limited)).await,
                spelled(&[&[A, Q]]),
                "{kind:?}"
            );
            assert_eq!(metric(&limited, "window_applied"), Some(0), "{kind:?}");
        }
    }

    #[tokio::test]
    async fn partitions_cover_the_scan_exactly() {
        let fixture = generated().await;
        let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
        let expected = fixture.rows(partitioned(&plan, 1)).await;
        assert_eq!(expected.len(), 10_000);
        let Precision::Inexact(total) = num_rows(&plan) else {
            panic!("a non-empty scan has an inexact row count");
        };
        for n in 1..=4 {
            let plan = partitioned(&plan, n);
            assert_eq!(plan.properties().output_partitioning().partition_count(), n);
            let mut rows = Vec::new();
            for partition in 0..n {
                rows.extend(fixture.partition_rows(&plan, partition).await);
                assert_eq!(
                    partition_num_rows(&plan, Some(partition)),
                    Precision::Inexact(total.div_ceil(n)),
                    "{n} partitions"
                );
            }
            rows.sort();
            assert_eq!(rows, expected, "{n} partitions");
        }
    }

    #[tokio::test]
    async fn a_fetch_caps_the_statistics() {
        let fixture = generated().await;
        let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
        let limited = plan.with_fetch(Some(10)).expect("the scan takes a fetch");
        assert_eq!(num_rows(&limited), Precision::Inexact(10));
        let bytes = StatisticsContext::new()
            .compute(limited.as_ref(), &StatisticsArgs::new())
            .expect("statistics")
            .total_byte_size;
        assert_eq!(bytes, Precision::Inexact(10 * 3 * size_of::<i64>()));
        assert_eq!(
            partition_num_rows(&limited, Some(0)),
            Precision::Inexact(10)
        );
        // Above the row count, the fetch caps nothing.
        let wide = plan
            .with_fetch(Some(1_000_000))
            .expect("the scan takes a fetch");
        assert_eq!(num_rows(&wide), num_rows(&plan));
    }

    /// `column >= lo AND column <= hi`.
    fn between(
        column: &Arc<dyn PhysicalExpr>,
        lo: i64,
        hi: i64,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(Arc::clone(column), Operator::GtEq, lit(lo))),
            Operator::And,
            Arc::new(BinaryExpr::new(Arc::clone(column), Operator::LtEq, lit(hi))),
        ))
    }

    #[tokio::test]
    async fn range_keeps_are_measured_and_covering_ones_skipped() {
        let fixture = generated().await;
        let plan = fixture
            .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
            .await;
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let unfiltered = fixture.rows(Arc::clone(&plan)).await;
        // vortex-rdf knows a column's bounds only for pushed-down equalities, so set a (true)
        // bound for the subjects: every code.
        let mut bounded = scan_of(&plan).clone();
        bounded.view_statistics.code_bounds[QuadColumn::S as usize] =
            Some((0, i64::MAX as u64));
        let plan: Arc<dyn ExecutionPlan> = Arc::new(bounded);

        // A range inside the subjects' codes prunes: it is applied and its width recorded.
        let (lo, hi) = (
            fixture.code("<http://ex/s3>").await as i64,
            fixture.code("<http://ex/s6>").await as i64,
        );
        let narrowed = pushed(
            &plan,
            vec![dynamic(
                vec![Arc::clone(&subject)],
                between(&subject, lo, hi),
            )],
        );
        let narrowed_rows = fixture.rows(Arc::clone(&narrowed)).await;
        assert!(narrowed_rows.len() < unfiltered.len());
        assert_eq!(metric(&narrowed, "keeps_applied"), Some(1));
        assert_eq!(metric(&narrowed, "keeps_skipped"), Some(0));
        assert_eq!(
            metric(&narrowed, "keep_range_codes"),
            Some((hi - lo + 1) as usize)
        );

        // A range holding every code of the column prunes nothing: it is skipped.
        let covering = pushed(
            &plan,
            vec![dynamic(
                vec![Arc::clone(&subject)],
                between(&subject, 0, i64::MAX),
            )],
        );
        assert_eq!(fixture.rows(Arc::clone(&covering)).await, unfiltered);
        assert_eq!(metric(&covering, "keeps_applied"), Some(0));
        assert_eq!(metric(&covering, "keeps_skipped"), Some(1));
        assert_eq!(metric(&covering, "keep_range_codes"), Some(0));
    }

    #[tokio::test]
    async fn reset_state_drops_the_dynamic_filters() {
        let fixture = generated().await;
        let plan = fixture
            .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
            .await;
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let code = fixture.code("<http://ex/s3>").await as i64;
        let narrowed = pushed(
            &plan,
            vec![dynamic(
                vec![Arc::clone(&subject)],
                between(&subject, code, code),
            )],
        );
        assert_eq!(fixture.row_count(Arc::clone(&narrowed)).await, 1);
        let reset = narrowed.reset_state().expect("the state resets");
        assert!(scan_of(&reset).dynamic_filters.is_empty());
        assert_eq!(fixture.row_count(reset).await, 3_334);
    }

    #[tokio::test]
    async fn verbose_explain_shows_the_generation_and_the_dictionary() {
        let fixture = generated().await;
        let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
        let verbose = displayable(plan.as_ref()).indent(true).to_string();
        let id = fixture.dictionary.dictionary_id();
        assert!(verbose.contains("generation="), "{verbose}");
        assert!(
            verbose.contains(&format!("dictionary_id={id}")),
            "{verbose}"
        );
        let concise = displayable(plan.as_ref()).one_line().to_string();
        assert!(!concise.contains("dictionary_id"), "{concise}");
    }

    #[tokio::test]
    async fn dynamic_keeps_narrow_without_losing_rows() {
        let fixture = generated().await;
        let plan = fixture
            .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
            .await;
        let schema = plan.schema();
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let mut codes = Vec::new();
        for i in [0, 3, 6] {
            let code = fixture.code(&format!("<http://ex/s{i}>")).await;
            codes.push(lit(code as i64));
        }
        let listed = |codes: &[Arc<dyn PhysicalExpr>]| {
            in_list(Arc::clone(&subject), codes.to_vec(), &false, &schema)
                .expect("an IN list")
        };
        let expected: Vec<Vec<Option<String>>> = [0, 3, 6]
            .into_iter()
            .map(|i| vec![ex(&format!("s{i}")), ex(&format!("o{i}"))])
            .collect();

        // CollectLeft: `subject IN (...)`.
        let narrowed = pushed(
            &plan,
            vec![dynamic(vec![Arc::clone(&subject)], listed(&codes))],
        );
        assert_eq!(fixture.rows(Arc::clone(&narrowed)).await, expected);
        assert_eq!(metric(&narrowed, "keeps_applied"), Some(1));
        assert_eq!(metric(&narrowed, "keep_set_codes"), Some(3));

        // Partitioned: a CASE over the hash partitions, each with its own IN list.
        let case = CaseExpr::try_new(
            Some(Arc::new(BinaryExpr::new(
                Arc::clone(&subject),
                Operator::Modulo,
                lit(2i64),
            ))),
            vec![
                (lit(0i64), listed(&codes[..2])),
                (lit(1i64), listed(&codes[2..])),
            ],
            Some(lit(false)),
        )
        .expect("a CASE");
        let narrowed = pushed(
            &plan,
            vec![dynamic(vec![Arc::clone(&subject)], Arc::new(case))],
        );
        assert_eq!(fixture.rows(narrowed).await, expected);

        // A filter on a column the scan does not emit narrows nothing.
        let wider = Schema::new(vec![
            Field::new("s", DataType::Int64, false),
            Field::new("o", DataType::Int64, false),
            Field::new("x", DataType::Int64, true),
        ]);
        let other: Arc<dyn PhysicalExpr> = Arc::new(Column::new("x", 2));
        let filter =
            in_list(Arc::clone(&other), codes, &false, &wider).expect("an IN list");
        let unchanged = pushed(&plan, vec![dynamic(vec![other], filter)]);
        assert_eq!(fixture.row_count(Arc::clone(&unchanged)).await, 3_334);
        assert_eq!(metric(&unchanged, "keeps_applied"), Some(0));
    }

    #[tokio::test]
    async fn declared_order_holds_in_every_partition() {
        let fixture = generated().await;
        let mut declared = 0;
        for pattern in [
            default_graph("?s", "?p", "?o"),
            default_graph("?s", "<http://ex/p1>", "?o"),
        ] {
            let plan = partitioned(&fixture.scan(&pattern, None).await, 4);
            if let Some(ordering) = plan.properties().output_ordering() {
                declared += 1;
                let columns: Vec<usize> = ordering
                    .iter()
                    .map(|sort| {
                        sort.expr
                            .downcast_ref::<Column>()
                            .expect("ordered by a column")
                            .index()
                    })
                    .collect();
                let mut rows = 0;
                for partition in 0..4 {
                    let ids = ids(&partition_batches(&plan, partition).await, &columns);
                    assert!(
                        ids.is_sorted(),
                        "{pattern:?}: partition {partition} is not sorted by [{ordering}]"
                    );
                    rows += ids.len();
                }
                assert!(rows > 0, "{pattern:?}");
            }
            let scan = scan_of(&plan);
            assert_eq!(
                declared_ordering(
                    scan.view_statistics.sort_order,
                    &scan.resolved,
                    &scan.schema,
                    false
                ),
                None
            );
        }
        assert_eq!(declared, if declare_order_enabled() { 2 } else { 0 });
    }

    #[tokio::test]
    async fn explain_lists_the_pushdowns() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
        let plan = partitioned(&plan, 4)
            .with_fetch(Some(10))
            .expect("the scan takes a fetch");
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let plan = pushed(&plan, vec![dynamic(vec![subject], lit(true))]);
        let line = displayable(plan.as_ref()).one_line().to_string();
        for expected in ["partitions=4", "fetch=10", "dynamic_filters=1"] {
            assert!(line.contains(expected), "{expected}: {line}");
        }
        if declare_order_enabled() {
            assert!(line.contains("order=["), "{line}");
        }
    }

    #[tokio::test]
    async fn reset_state_reruns_the_first_poll() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            // The graph keep runs at the first poll.
            let named = pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o");
            let plan = fixture.scan(&named, None).await;
            let rows = fixture.rows(Arc::clone(&plan)).await;
            let reset = Arc::clone(&plan).reset_state().expect("the state resets");
            assert_eq!(fixture.rows(Arc::clone(&reset)).await, rows, "{kind:?}");
            assert_eq!(metric(&reset, "keeps_applied"), Some(1), "{kind:?}");
        }
    }

    #[tokio::test]
    async fn index_orders_are_declared_only_for_file_backed_views() {
        let fixture = Fixture::from_nquads(
            &generated_nquads(10_000),
            FixtureStore::Resident,
            vec![IndexType::SecondaryByCopy],
        )
        .await;
        let mut index_ordered = 0;
        for active_graph in [ActiveGraph::DefaultGraph, ActiveGraph::AllGraphs] {
            let scanned = pattern(active_graph, None, "?s", "<http://ex/p1>", "?o");
            let plan = fixture.scan(&scanned, None).await;
            let statistics = &scan_of(&plan).view_statistics;
            assert!(!statistics.file_backed, "{scanned:?}");
            let declared = plan.properties().output_ordering().is_some();
            match statistics.sort_order {
                // A keep may read an in-memory view an index serves in base order.
                Some(SortOrder::Posg | SortOrder::Ospg) => {
                    index_ordered += 1;
                    assert!(!declared, "{scanned:?}");
                }
                // A keep that falls back to base order still holds `Spog`.
                Some(SortOrder::Spog) => {
                    assert_eq!(declared, declare_order_enabled(), "{scanned:?}");
                }
                None => assert!(!declared, "{scanned:?}"),
            }
        }
        // Over all graphs, `index:posg` serves the pattern in memory too.
        assert!(index_ordered > 0, "no in-memory view in an index's order");
    }

    #[tokio::test]
    async fn order_drift_fails_the_scan() {
        if !declare_order_enabled() {
            return;
        }
        let fixture = generated().await;
        let plan = fixture
            .scan(&default_graph("?s", "<http://ex/p1>", "?o"), None)
            .await;
        let scan = scan_of(&plan);
        assert_eq!(scan.view_statistics.sort_order, Some(SortOrder::Posg));
        assert!(scan.ordering.is_some());
        // As if the first poll's view read in another order than the one planned (e.g., a keep
        // of an in-memory served view that falls back to base order).
        let mut drifted = scan.with_partitions(2);
        drifted.view_statistics.sort_order = Some(SortOrder::Spog);
        let drifted: Arc<dyn ExecutionPlan> = Arc::new(drifted);
        let error = collect(drifted, Arc::new(TaskContext::default()))
            .await
            .expect_err("rows out of the declared order are never emitted");
        assert!(
            error
                .to_string()
                .contains("RDF_FUSION_VORTEX_DECLARE_ORDER"),
            "{error}"
        );
    }
}
