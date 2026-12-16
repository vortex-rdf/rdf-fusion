//! The scan leaf: a matched vortex-rdf view streamed as `Int64` id columns.

use crate::convert::{codes_to_ids, equality_mask, graph_codes_to_ids};
use crate::dynamic_filters::{
    contains_dynamic_filter, hash_lookup_filters, keeps_from_dynamic_filters,
};
use crate::pattern::ResolvedPattern;
use crate::statistics::{partition_count, partition_share, scan_statistics};
use crate::{VortexObjectIdDictionary, VortexStorageError};
use datafusion::arrow::array::{ArrayRef, BooleanArray, RecordBatch, RecordBatchOptions};
use datafusion::arrow::compute::filter_record_batch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::cast::as_boolean_array;
use datafusion::common::instant::Instant;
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
/// The metric that is one when the first poll switched from an index's view to the base.
const SWITCHED_TO_BASE: &str = "switched_to_base";

/// The factor by which reading the base must read fewer rows than the planned view to switch.
const SWITCH_FACTOR: usize = 4;

/// What a scan served by an index needs to switch to the base at its first poll.
#[derive(Clone)]
pub(crate) struct SwitchTarget {
    /// The whole store, sorted by subject.
    pub base: VortexRdfStore,
    /// Encodes the pattern's constants into keeps on the base.
    pub dictionary: Arc<VortexObjectIdDictionary>,
}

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
/// Scans declare no output ordering, allowing the first poll to switch an index-served scan to
/// the subject-sorted base table when a dynamic filter selectively narrows the subject column.
/// The dynamic filters narrow the scan via keeps, and any residual `hash_lookup` predicates are
/// evaluated per batch; the scan still answers `PushedDown::No` so the join checks exact equality.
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
    /// The base store to switch to when an index serves the view and a subject keep is selective.
    switch: Option<SwitchTarget>,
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
            switch: None,
            first_poll: Arc::new(OnceCell::new()),
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Enables switching to `target` at the first poll when an index serves this scan's view.
    pub(crate) fn with_switch(mut self, target: SwitchTarget) -> Self {
        if self.view_statistics.served_component.is_some() {
            self.switch = Some(target);
        }
        self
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
            switched_to_base: counter(SWITCHED_TO_BASE),
            vortex_wait,
            code_bounds: self.view_statistics.code_bounds,
            switch: self.switch.clone(),
            resolved: Arc::clone(&self.resolved),
            planned_order: self.view_statistics.sort_order,
            planned_rows: self.view_statistics.rows.upper_bound,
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
    keeps_applied: Count,
    keep_set_codes: Count,
    keep_range_codes: Count,
    keeps_skipped: Count,
    window_applied: Count,
    switched_to_base: Count,
    vortex_wait: Time,
    /// The view's code bounds at planning, per quad column.
    code_bounds: [Option<(TermCode, TermCode)>; 4],
    switch: Option<SwitchTarget>,
    resolved: Arc<ResolvedPattern>,
    /// The planned view's order and row upper bound.
    planned_order: Option<SortOrder>,
    planned_rows: usize,
}

/// Shared result of the first poll: the narrowed partitions and any residual batch filters.
struct PreparedScan {
    parts: Arc<[VortexRdfStore]>,
    residual_filters: Vec<Arc<dyn PhysicalExpr>>,
}

impl FirstPoll {
    /// The view, narrowed and cut into at most `partitions` pieces, together with any residual
    /// `hash_lookup` filters to evaluate per batch.
    async fn run(self) -> DFResult<Arc<PreparedScan>> {
        // In column order, the graph's last: a keep on the subject, which a store sorted by
        // subject locates without a read, narrows first.
        let mut keeps = keeps_from_dynamic_filters(&self.dynamic_filters, &self.columns)?;
        keeps.extend(self.graph_keep.clone().map(|keep| (QuadColumn::G, keep)));
        let residual_filters = hash_lookup_filters(&self.dynamic_filters)?;

        // A range that covers all the codes of its column admits every row: reading the column
        // to apply it would prune nothing. Skipping a keep is always safe, as keeps only prune.
        let before = keeps.len();
        keeps.retain(|(column, keep)| {
            !covers_bounds(keep, self.code_bounds[*column as usize])
        });
        self.keeps_skipped.add(before - keeps.len());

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
        }

        let mut view = if let Some(switched) = self.try_switch(&keeps).await? {
            self.switched_to_base.add(1);
            switched
        } else if !keeps.is_empty() {
            waited(&self.vortex_wait, self.view.keep_many(&keeps)).await?
        } else {
            self.view
        };
        // Only window the view when no per-batch residual check can drop rows before `fetch`.
        if residual_filters.is_empty()
            && let Some(limit) = self.window
        {
            self.window_applied.add(1);
            view = waited(&self.vortex_wait, view.window(0, limit)).await?;
        }
        let parts = waited(&self.vortex_wait, view.partitions(self.partitions)).await?;
        Ok(Arc::new(PreparedScan {
            parts: parts.into(),
            residual_filters,
        }))
    }

    /// The subject-sorted base table narrowed to the pattern constants and dynamic keeps, when
    /// a subject keep makes reading the base clearly cheaper than scanning the planned index view.
    async fn try_switch(
        &self,
        keeps: &[(QuadColumn, Keep)],
    ) -> DFResult<Option<VortexRdfStore>> {
        let Some(target) = &self.switch else {
            return Ok(None);
        };
        if self.resolved.is_bound(QuadColumn::S) || self.locates_subject() {
            return Ok(None);
        }
        let Some((_, subject_keep)) =
            keeps.iter().find(|(column, _)| *column == QuadColumn::S)
        else {
            return Ok(None);
        };
        let located = waited(
            &self.vortex_wait,
            target.base.keep(QuadColumn::S, subject_keep),
        )
        .await?;
        let rows = located
            .view_statistics()
            .map_err(vortex_error)?
            .rows
            .upper_bound;
        if rows == 0 {
            return Ok(Some(located));
        }
        if rows.saturating_mul(SWITCH_FACTOR) > self.planned_rows {
            return Ok(None);
        }

        let base_bounds = target
            .base
            .view_statistics()
            .map_err(vortex_error)?
            .code_bounds;
        let dictionary = &target.dictionary;
        let mut base_keeps: Vec<(QuadColumn, Keep)> = Vec::new();
        let resolved = &self.resolved;
        if let Some(predicate) = &resolved.predicate {
            let Some(code) = dictionary.encode_term(predicate.into()).await? else {
                return Ok(None);
            };
            base_keeps.push((QuadColumn::P, Keep::set([code])));
        }
        if let Some(object) = &resolved.object {
            let Some(code) = dictionary.encode_term(object.as_ref()).await? else {
                return Ok(None);
            };
            base_keeps.push((QuadColumn::O, Keep::set([code])));
        }
        if let Some(graph) = &resolved.graph {
            let Some(code) = dictionary.encode_graph(graph.as_ref()).await? else {
                return Ok(None);
            };
            // Skip the graph keep when every quad in the base store already belongs to `graph`.
            if base_bounds[QuadColumn::G as usize] != Some((code, code)) {
                base_keeps.push((QuadColumn::G, Keep::set([code])));
            }
        }
        base_keeps.extend(
            keeps
                .iter()
                .filter(|(column, _)| *column != QuadColumn::S)
                .cloned(),
        );
        if base_keeps.is_empty() {
            return Ok(Some(located));
        }
        let view = waited(&self.vortex_wait, located.keep_many(&base_keeps)).await?;
        Ok(Some(view))
    }

    /// Whether the planned view's sort order puts `S` right after the bound columns, so the
    /// index already locates a subject keep by bisection.
    fn locates_subject(&self) -> bool {
        use QuadColumn::{G, O, P, S};
        let columns = match self.planned_order {
            Some(SortOrder::Spog) | None => return true,
            Some(SortOrder::Posg) => [P, O, S, G],
            Some(SortOrder::Ospg) => [O, S, P, G],
        };
        columns
            .into_iter()
            .find(|column| !self.resolved.is_bound(*column))
            == Some(S)
    }
}

/// Whether `keep` is a range that holds every code in `bounds` (the known bounds of its column).
fn covers_bounds(keep: &Keep, bounds: Option<(TermCode, TermCode)>) -> bool {
    match (keep, bounds) {
        (Keep::Range(lo, hi), Some((min, max))) => lo <= &min && &max < hi,
        _ => false,
    }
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

    /// The batch of `chunk`, which holds one buffer per read column, filtered by `residual_filters`.
    fn batch(
        &self,
        chunk: Vec<Buffer<TermCode>>,
        residual_filters: &[Arc<dyn PhysicalExpr>],
    ) -> DFResult<RecordBatch> {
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
        let mut batch = RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &options,
        )?;
        if let Some(mask) = mask {
            batch = filter_record_batch(&batch, &BooleanArray::new(mask, None))?;
        }
        filter_batch(batch, residual_filters)
    }
}

/// Evaluates `filters` on `batch` in order, returning only rows for which every filter is true.
fn filter_batch(
    mut batch: RecordBatch,
    filters: &[Arc<dyn PhysicalExpr>],
) -> DFResult<RecordBatch> {
    for filter in filters {
        if batch.num_rows() == 0 {
            break;
        }
        let mask = filter.evaluate(&batch)?.into_array(batch.num_rows())?;
        let mask = as_boolean_array(&mask)?;
        batch = filter_record_batch(&batch, mask)?;
    }
    Ok(batch)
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
    use crate::test_util::{
        FIXTURE_STORES, Fixture, FixtureStore, generated_nquads, quad_pattern,
    };
    use datafusion::arrow::array::{Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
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
    async fn a_scan_of_its_whole_view_counts_exactly() {
        for kind in FIXTURE_STORES {
            let fixture = Fixture::new(kind).await;
            let rows = num_rows(&fixture.scan(&default_graph("?s", P, "?o"), None).await);
            match kind {
                FixtureStore::Resident => assert_eq!(rows, Precision::Exact(3)),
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
    async fn rows_dropped_from_the_view_make_the_count_a_bound() {
        for kind in FIXTURE_STORES {
            let generated = Fixture::from_nquads(
                &generated_nquads(10_000),
                kind,
                vec![IndexType::SecondaryByCopy],
            )
            .await;
            let p0 = generated
                .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
                .await;
            assert_eq!(num_rows(&p0), Precision::Exact(3_334), "{kind:?}");
            // The dynamic filters narrow the view at the first poll.
            let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
            let code = generated.code("<http://ex/s3>").await as i64;
            let narrowed = pushed(
                &p0,
                vec![dynamic(
                    vec![Arc::clone(&subject)],
                    between(&subject, code, code),
                )],
            );
            assert_eq!(num_rows(&narrowed), Precision::Inexact(3_334), "{kind:?}");
            // The repeated variable is checked on the codes read.
            let repeated = generated.scan(&default_graph("?x", "?p", "?x"), None).await;
            assert_eq!(
                scan_of(&repeated).view_statistics.rows.exact,
                Some(10_000),
                "{kind:?}"
            );
            assert_eq!(num_rows(&repeated), Precision::Inexact(10_000), "{kind:?}");
            // The named graphs are kept at the first poll.
            let fixture = Fixture::new(kind).await;
            let named = fixture
                .scan(
                    &pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o"),
                    None,
                )
                .await;
            assert_eq!(
                scan_of(&named).view_statistics.rows.exact,
                Some(6),
                "{kind:?}"
            );
            assert_eq!(num_rows(&named), Precision::Inexact(6), "{kind:?}");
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
        // The scan counts its whole view exactly; a partition's share is an estimate.
        assert_eq!(num_rows(&plan), Precision::Exact(expected.len()));
        for n in 1..=4 {
            let plan = partitioned(&plan, n);
            assert_eq!(plan.properties().output_partitioning().partition_count(), n);
            let mut rows = Vec::new();
            for partition in 0..n {
                rows.extend(fixture.partition_rows(&plan, partition).await);
                assert_eq!(
                    partition_num_rows(&plan, Some(partition)),
                    Precision::Inexact(expected.len().div_ceil(n)),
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
        assert_eq!(num_rows(&limited), Precision::Exact(10));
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
        assert!(plan.properties().output_ordering().is_none());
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
    async fn switches_index_served_scan_to_base_on_selective_subject_keep() {
        let fixture = generated().await;
        let plan = fixture
            .scan(&default_graph("?s", "<http://ex/p1>", "?o"), None)
            .await;
        assert_eq!(
            scan_of(&plan).view_statistics.sort_order,
            Some(SortOrder::Posg)
        );
        let s1 = fixture.code("<http://ex/s1>").await as i64;
        let s301 = fixture.code("<http://ex/s301>").await as i64;
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let filter = in_list(
            Arc::clone(&subject),
            vec![lit(s1), lit(s301)],
            &false,
            &plan.schema(),
        )
        .unwrap();
        let narrowed = pushed(&plan, vec![dynamic(vec![subject], filter)]);
        let rows = fixture.rows(Arc::clone(&narrowed)).await;
        assert_eq!(rows.len(), 2);
        assert_eq!(metric(&narrowed, "switched_to_base"), Some(1));
    }

    #[tokio::test]
    async fn hash_lookup_dynamic_filter_drops_rows_inside_scan_and_honors_fetch() {
        use datafusion::arrow::array::Int64Array;
        use datafusion::common::NullEquality;
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion::logical_expr::JoinType;
        use datafusion::physical_optimizer::PhysicalOptimizerRule;
        use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
        use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};

        let fixture = generated().await;
        let probe = fixture
            .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
            .await;

        // Three sparse subjects: their min..max range spans hundreds of rows, while only 3 match.
        let mut wanted = Vec::new();
        for i in [0, 300, 900] {
            wanted.push(fixture.code(&format!("<http://ex/s{i}>")).await as i64);
        }
        let build_schema =
            Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let build_batch = RecordBatch::try_new(
            Arc::clone(&build_schema),
            vec![Arc::new(Int64Array::from(wanted.clone()))],
        )
        .unwrap();
        let build =
            MemorySourceConfig::try_new_exec(&[vec![build_batch]], build_schema, None)
                .unwrap();

        let join: Arc<dyn ExecutionPlan> = Arc::new(
            HashJoinExec::try_new(
                build,
                probe,
                vec![(
                    Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
                    Arc::new(Column::new("s", 0)) as Arc<dyn PhysicalExpr>,
                )],
                None,
                &JoinType::Inner,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )
            .unwrap(),
        );

        // Force DataFusion to push `range AND hash_lookup` instead of an `IN` list.
        let mut config = ConfigOptions::default();
        config.optimizer.enable_dynamic_filter_pushdown = true;
        config
            .optimizer
            .hash_join_inlist_pushdown_max_distinct_values = 1;

        let optimized = FilterPushdown::new_post_optimization()
            .optimize(join, &config)
            .unwrap();
        let task_ctx = Arc::new(
            TaskContext::default()
                .with_session_config(datafusion::prelude::SessionConfig::from(config)),
        );

        let batches = collect(Arc::clone(&optimized), Arc::clone(&task_ctx))
            .await
            .unwrap();
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 3);

        // The scan itself must have emitted only the 3 matching rows (not the entire min..max span).
        let join_node = optimized.downcast_ref::<HashJoinExec>().unwrap();
        let scan_plan = Arc::clone(join_node.right());
        assert!(
            metric(&scan_plan, "rows_read").unwrap_or(0) > 3,
            "expected the min..max range to span more than 3 rows"
        );
        assert_eq!(scan_plan.metrics().and_then(|m| m.output_rows()), Some(3));

        // With `fetch = Some(2)` and the already-populated `hash_lookup` filter, the scan must
        // not apply `view.window(0, 2)` before filtering (which would drop matching rows).
        let fetched = scan_plan.with_fetch(Some(2)).unwrap();
        let fetched_batches = collect(Arc::clone(&fetched), task_ctx).await.unwrap();
        let fetched_rows: usize = fetched_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(fetched_rows, 2);
        assert_eq!(metric(&fetched, "window_applied"), Some(0));
    }
}
