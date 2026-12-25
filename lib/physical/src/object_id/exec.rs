use crate::object_id::evaluator::{ObjectIdDecoder, TermEvaluator, TermExpr};
use datafusion::arrow::array::{ArrayRef, RecordBatch};
use datafusion::arrow::compute::BatchCoalescer;
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion::common::{
    ColumnStatistics, Statistics, assert_eq_or_internal_err, internal_err,
};
use datafusion::config::ConfigOptions;
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::ScalarUDF;
use datafusion::physical_expr::equivalence::ProjectionMapping;
use datafusion::physical_expr::expressions::{Column as PhysicalColumn, col};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_expr_common::physical_expr::fmt_sql;
use datafusion::physical_plan::coop::make_cooperative;
use datafusion::physical_plan::execution_plan::{
    CardinalityEffect, apply_expression_roots,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, Time,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    Partitioning, PlanProperties, StatisticsArgs,
};
use futures::Stream;
use futures::future::BoxFuture;
use rdf_fusion_common::DFResult;
use std::collections::HashSet;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

fn has_sort_below(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.is::<SortExec>() || plan.is::<SortPreservingMergeExec>() {
        return true;
    }
    let children = plan.children();
    if children.len() == 1
        && plan
            .maintains_input_order()
            .first()
            .copied()
            .unwrap_or(false)
    {
        return has_sort_below(children[0]);
    }
    false
}

/// Whether an operator can keep its properties if its input `a` is replaced with `b`.
///
/// Most optimizer rules that rewrite an input leave its properties alone, and comparing them is
/// much cheaper than projecting them again. DataFusion's operators above can then keep theirs, too.
fn have_same_properties(a: &dyn ExecutionPlan, b: &dyn ExecutionPlan) -> bool {
    let (a, b) = (a.properties(), b.properties());
    if Arc::ptr_eq(a, b) {
        return true;
    }

    let same_partitioning = match (&a.partitioning, &b.partitioning) {
        // DataFusion never considers these equal.
        (Partitioning::UnknownPartitioning(a), Partitioning::UnknownPartitioning(b)) => {
            a == b
        }
        (a, b) => a == b,
    };
    let (a_eq, b_eq) = (&a.eq_properties, &b.eq_properties);
    same_partitioning
        && a.emission_type == b.emission_type
        && a.boundedness == b.boundedness
        && a_eq.schema() == b_eq.schema()
        && a_eq.eq_group().has_same_classes(b_eq.eq_group())
        && a_eq.oeq_class() == b_eq.oeq_class()
        && a_eq.constraints() == b_eq.constraints()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectIdDecodingExecProjection {
    Column {
        source_column: String,
        target_column: String,
    },
    Decode {
        source_column: String,
        target_column: String,
    },
    /// Evaluates `expr`, whose only input column is the decoded `source_column`.
    Evaluate {
        source_column: String,
        target_column: String,
        expr: Arc<dyn PhysicalExpr>,
    },
}

impl ObjectIdDecodingExecProjection {
    fn source_column(&self) -> &str {
        match self {
            Self::Column { source_column, .. }
            | Self::Decode { source_column, .. }
            | Self::Evaluate { source_column, .. } => source_column,
        }
    }

    fn target_column(&self) -> &str {
        match self {
            Self::Column { target_column, .. }
            | Self::Decode { target_column, .. }
            | Self::Evaluate { target_column, .. } => target_column,
        }
    }

    fn with_target_column(mut self, name: &str) -> Self {
        match &mut self {
            Self::Column { target_column, .. }
            | Self::Decode { target_column, .. }
            | Self::Evaluate { target_column, .. } => name.clone_into(target_column),
        }
        self
    }
}

enum DecodeBatchTask {
    Retain {
        src_idx: usize,
    },
    Decode {
        src_idx: usize,
        decoder: ObjectIdDecoder,
    },
    Evaluate {
        src_idx: usize,
        evaluator: TermEvaluator,
    },
}

#[derive(Debug, Clone)]
pub struct DecodeObjectIdsExec {
    input: Arc<dyn ExecutionPlan>,
    projections: Vec<ObjectIdDecodingExecProjection>,
    decoding_udf: Arc<ScalarUDF>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl DecodeObjectIdsExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        projections: Vec<ObjectIdDecodingExecProjection>,
        decoding_udf: Arc<ScalarUDF>,
    ) -> DFResult<Self> {
        let input_schema = input.schema();
        let mut fields = Vec::with_capacity(projections.len());
        let mut mapping_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> =
            Vec::with_capacity(projections.len());
        let default_config = Arc::new(ConfigOptions::default());
        let decode_expr = |source_column: &str| -> DFResult<Arc<dyn PhysicalExpr>> {
            Ok(Arc::new(ScalarFunctionExpr::try_new(
                Arc::clone(&decoding_udf),
                vec![col(source_column, &input_schema)?],
                &input_schema,
                Arc::clone(&default_config),
            )?))
        };

        for proj in &projections {
            match proj {
                ObjectIdDecodingExecProjection::Column {
                    source_column: source_column_name,
                    target_column: target_column_name,
                } => {
                    let src_idx = input_schema.index_of(source_column_name)?;
                    let mut field = input_schema.field(src_idx).as_ref().clone();
                    if source_column_name != target_column_name {
                        field = field.with_name(target_column_name.clone());
                    }
                    fields.push(Arc::new(field));
                    mapping_exprs.push((
                        Arc::new(PhysicalColumn::new(source_column_name, src_idx)),
                        target_column_name.clone(),
                    ));
                }
                ObjectIdDecodingExecProjection::Decode {
                    source_column: source_column_name,
                    target_column: target_column_name,
                } => {
                    let decoded = decode_expr(source_column_name)?;
                    let field = decoded.return_field(&input_schema)?.as_ref().clone();
                    fields.push(Arc::new(field.with_name(target_column_name.clone())));
                    mapping_exprs.push((decoded, target_column_name.clone()));
                }
                ObjectIdDecodingExecProjection::Evaluate {
                    source_column,
                    target_column,
                    expr,
                } => {
                    let decoded = decode_expr(source_column)?;
                    let expr = replace_columns(Arc::clone(expr), &decoded)?;
                    let field = expr.return_field(&input_schema)?.as_ref().clone();
                    fields.push(Arc::new(field.with_name(target_column.clone())));
                    mapping_exprs.push((expr, target_column.clone()));
                }
            }
        }
        let schema = Arc::new(Schema::new(fields));

        // Project input equivalence properties and partitioning so non-decoded columns retain
        // their ordering/equivalences through decoding.
        let input_props = input.properties();
        let projection_mapping =
            ProjectionMapping::try_new(mapping_exprs, &input_schema)?;
        let eq_properties = input_props
            .eq_properties
            .project(&projection_mapping, Arc::clone(&schema));
        let output_partitioning = input
            .output_partitioning()
            .project(&projection_mapping, &input_props.eq_properties);

        let properties = Arc::new(PlanProperties::new(
            eq_properties,
            output_partitioning,
            input_props.emission_type,
            input.boundedness(),
        ));
        Ok(Self {
            input,
            projections,
            decoding_udf,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// The plan that produces the object ids.
    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// The input column that the output column `index` retains, or `None` if it is decoded.
    pub fn retained_input_column(&self, index: usize) -> Option<usize> {
        match &self.projections[index] {
            ObjectIdDecodingExecProjection::Column { source_column, .. } => {
                self.input.schema().index_of(source_column).ok()
            }
            ObjectIdDecodingExecProjection::Decode { .. }
            | ObjectIdDecodingExecProjection::Evaluate { .. } => None,
        }
    }

    /// Whether the output column `index` contains decoded terms.
    pub fn is_decoded(&self, index: usize) -> bool {
        matches!(
            self.projections[index],
            ObjectIdDecodingExecProjection::Decode { .. }
        )
    }

    /// This operator with each of the `exprs` in place of the decoded output column that it is
    /// listed with, which must be the only output column that the expression refers to.
    pub fn with_evaluated_columns(
        &self,
        exprs: &[(usize, Arc<dyn PhysicalExpr>)],
    ) -> DFResult<Self> {
        let mut projections = self.projections.clone();
        for (index, expr) in exprs {
            let ObjectIdDecodingExecProjection::Decode { source_column, .. } =
                &projections[*index]
            else {
                return internal_err!("Output column {index} is not decoded");
            };
            let decoded = PhysicalColumn::new(&format!("decode({source_column})"), 0);
            projections[*index] = ObjectIdDecodingExecProjection::Evaluate {
                source_column: source_column.clone(),
                target_column: fmt_sql(expr.as_ref()).to_string(),
                expr: replace_columns(Arc::clone(expr), &(Arc::new(decoded) as _))?,
            };
        }
        Self::try_new(
            Arc::clone(&self.input),
            projections,
            Arc::clone(&self.decoding_udf),
        )
    }
}

/// Replaces all columns in `expr`.
fn replace_columns(
    expr: Arc<dyn PhysicalExpr>,
    replacement: &Arc<dyn PhysicalExpr>,
) -> DFResult<Arc<dyn PhysicalExpr>> {
    expr.transform(|expr| {
        Ok(if expr.is::<PhysicalColumn>() {
            Transformed::yes(Arc::clone(replacement))
        } else {
            Transformed::no(expr)
        })
    })
    .data()
}

impl DisplayAs for DecodeObjectIdsExec {
    fn fmt_as(
        &self,
        _t: DisplayFormatType,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let cols = self
            .projections
            .iter()
            .map(|p| match p {
                ObjectIdDecodingExecProjection::Column {
                    source_column: source_column_name,
                    target_column: target_column_name,
                } => {
                    if source_column_name == target_column_name {
                        source_column_name.clone()
                    } else {
                        format!("{source_column_name} as {target_column_name}")
                    }
                }
                ObjectIdDecodingExecProjection::Decode {
                    source_column: source_column_name,
                    target_column: target_column_name,
                } => {
                    format!("decode({source_column_name}) as {target_column_name}")
                }
                ObjectIdDecodingExecProjection::Evaluate { expr, .. } => {
                    fmt_sql(expr.as_ref()).to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "DecodeObjectIdsExec: projections=[{cols}]")
    }
}

impl ExecutionPlan for DecodeObjectIdsExec {
    fn name(&self) -> &str {
        "DecodeObjectIdsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // Work around DataFusion 55's `handle_custom_pushdown`, which blindly pushes a parent
        // `SortExec` through any custom operator reporting `maintains_input_order() == [true]`
        // without checking whether the operator changes the sort key's type. Report `true` only
        // when there is a `SortExec` below us in an order-maintaining chain (including when a
        // `ProjectionExec` between us and the sort projected away the sort key).
        vec![has_sort_below(&self.input)]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        let evaluated = self.projections.iter().filter_map(|p| match p {
            ObjectIdDecodingExecProjection::Evaluate { expr, .. } => Some(expr),
            _ => None,
        });
        apply_expression_roots(evaluated, f)
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        assert_eq_or_internal_err!(
            children.len(),
            1,
            "DecodeObjectIdsExec wrong number of children"
        );
        let input = children.swap_remove(0);
        if have_same_properties(self.input.as_ref(), input.as_ref()) {
            return Ok(Arc::new(Self {
                input,
                ..Self::clone(&self)
            }));
        }

        let mut new_plan = DecodeObjectIdsExec::try_new(
            input,
            self.projections.clone(),
            Arc::clone(&self.decoding_udf),
        )?;
        new_plan.metrics = self.metrics.clone();
        Ok(Arc::new(new_plan))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input_stream = self.input.execute(partition, Arc::clone(&context))?;

        let baseline_metrics = BaselineMetrics::new(&self.metrics, partition);
        let input_schema = self.input.schema();

        let mut decode_tasks = Vec::with_capacity(self.projections.len());
        for projection in &self.projections {
            let src_idx = input_schema.index_of(projection.source_column())?;
            let decoder = || {
                ObjectIdDecoder::try_new(
                    Arc::clone(&self.decoding_udf),
                    Arc::clone(&input_schema.fields()[src_idx]),
                    Arc::clone(context.session_config().options()),
                )
            };
            decode_tasks.push(match projection {
                ObjectIdDecodingExecProjection::Column { .. } => {
                    DecodeBatchTask::Retain { src_idx }
                }
                ObjectIdDecodingExecProjection::Decode { .. } => {
                    DecodeBatchTask::Decode {
                        src_idx,
                        decoder: decoder()?,
                    }
                }
                ObjectIdDecodingExecProjection::Evaluate { expr, .. } => {
                    DecodeBatchTask::Evaluate {
                        src_idx,
                        evaluator: TermEvaluator::new(
                            TermExpr::new(decoder()?, Arc::clone(expr)),
                            MemoryConsumer::new(self.name())
                                .register(context.memory_pool()),
                        ),
                    }
                }
            });
        }

        let target_batch_size = context.session_config().batch_size();
        let coalescer = BatchCoalescer::new(input_schema, target_batch_size);

        let stream = DecodingStream {
            input: input_stream,
            coalescer,
            schema: Arc::clone(&self.schema),
            decode_tasks,
            baseline_metrics,
            decoding_future: None,
            is_exhausted: false,
        };

        // The joins below can turn one batch of a scan into thousands without yielding. Meanwhile,
        // a task that this one has woken may have to wait, even if another core is idle.
        Ok(make_cooperative(Box::pin(stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    /// Takes over a `projection` that only selects and renames columns, so that the columns it
    /// does not need are dropped before decoding.
    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let mut projections = Vec::with_capacity(projection.expr().len());
        let mut decoded = HashSet::new();
        for ProjectionExpr { expr, alias } in projection.expr() {
            let Some(column) = expr.downcast_ref::<PhysicalColumn>() else {
                return Ok(None);
            };
            let projection = &self.projections[column.index()];
            if !matches!(projection, ObjectIdDecodingExecProjection::Column { .. })
                && !decoded.insert(column.index())
            {
                // Decoding a column twice costs more than copying it.
                return Ok(None);
            }
            projections.push(projection.clone().with_target_column(alias));
        }

        let input_schema = self.input.schema();
        let project_input = |columns: Vec<(&str, &str)>| -> DFResult<_> {
            let exprs = columns
                .into_iter()
                .map(|(name, alias)| Ok((col(name, &input_schema)?, alias.to_owned())))
                .collect::<DFResult<Vec<_>>>()?;
            let input = ProjectionExec::try_new(exprs, Arc::clone(&self.input))?;
            Ok(Arc::new(input) as Arc<dyn ExecutionPlan>)
        };

        if decoded.is_empty() {
            let columns = projections
                .iter()
                .map(|p| (p.source_column(), p.target_column()))
                .collect();
            return project_input(columns).map(Some);
        }

        let needed = projections
            .iter()
            .map(ObjectIdDecodingExecProjection::source_column)
            .collect::<HashSet<_>>();
        let input = if needed.len() < input_schema.fields().len() {
            let columns = input_schema
                .fields()
                .iter()
                .map(|field| (field.name().as_str(), field.name().as_str()))
                .filter(|(name, _)| needed.contains(name))
                .collect();
            project_input(columns)?
        } else {
            Arc::clone(&self.input)
        };
        let exec = Self::try_new(input, projections, Arc::clone(&self.decoding_udf))?;
        Ok(Some(Arc::new(exec)))
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    /// Decoding keeps every row and maps each id to one term, so the row count, null counts and
    /// distinct counts carry over. A decoded column's bounds and sizes are those of its ids, not
    /// of its terms, so they are dropped.
    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DFResult<Arc<Statistics>> {
        let input = &input_stats[0];
        let input_schema = self.input.schema();
        let column_statistics = self
            .projections
            .iter()
            .map(|projection| {
                Ok(match projection {
                    ObjectIdDecodingExecProjection::Column { source_column, .. } => {
                        let src_idx = input_schema.index_of(source_column)?;
                        input.column_statistics[src_idx].clone()
                    }
                    ObjectIdDecodingExecProjection::Decode { source_column, .. } => {
                        let src_idx = input_schema.index_of(source_column)?;
                        let ids = &input.column_statistics[src_idx];
                        ColumnStatistics {
                            null_count: ids.null_count,
                            distinct_count: ids.distinct_count,
                            ..ColumnStatistics::new_unknown()
                        }
                    }
                    ObjectIdDecodingExecProjection::Evaluate { .. } => {
                        ColumnStatistics::new_unknown()
                    }
                })
            })
            .collect::<DFResult<Vec<_>>>()?;
        Ok(Arc::new(Statistics {
            num_rows: input.num_rows,
            total_byte_size: Precision::Absent,
            column_statistics,
        }))
    }
}

/// The decoded batch, and the tasks for the next batch.
type DecodedBatch = (RecordBatch, Vec<DecodeBatchTask>);

pub struct DecodingStream {
    input: SendableRecordBatchStream,
    coalescer: BatchCoalescer,

    // Captured execution context
    schema: Arc<Schema>,
    /// Empty while the `decoding_future` uses the tasks.
    decode_tasks: Vec<DecodeBatchTask>,
    baseline_metrics: BaselineMetrics,

    // State machine for async processing
    decoding_future: Option<BoxFuture<'static, DFResult<DecodedBatch>>>,
    is_exhausted: bool,
}

impl Stream for DecodingStream {
    type Item = DFResult<RecordBatch>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let poll = loop {
            if let Some(mut fut) = self.decoding_future.take() {
                match fut.as_mut().poll(cx) {
                    Poll::Ready(Ok((batch, decode_tasks))) => {
                        self.decode_tasks = decode_tasks;
                        break Poll::Ready(Some(Ok(batch)));
                    }
                    Poll::Ready(Err(e)) => break Poll::Ready(Some(Err(e))),
                    Poll::Pending => {
                        self.decoding_future = Some(fut);
                        break Poll::Pending;
                    }
                }
            }

            if self.is_exhausted {
                match self.coalescer.finish_buffered_batch() {
                    Ok(_) => {}
                    Err(e) => break Poll::Ready(Some(Err(e.into()))),
                }
                if let Some(final_batch) = self.coalescer.next_completed_batch() {
                    self.spawn_decode_task(final_batch);
                    continue; // Process the newly spawned task
                }
                break Poll::Ready(None);
            }

            match ready!(Pin::new(&mut self.input).poll_next(cx)) {
                Some(Ok(batch)) => {
                    match self.coalescer.push_batch(batch) {
                        Ok(_) => {}
                        Err(e) => break Poll::Ready(Some(Err(e.into()))),
                    }
                    if let Some(coalesced_batch) = self.coalescer.next_completed_batch() {
                        self.spawn_decode_task(coalesced_batch);
                    }
                }
                Some(Err(e)) => break Poll::Ready(Some(Err(e))),
                None => {
                    self.is_exhausted = true;
                }
            }
        };
        self.baseline_metrics.record_poll(poll)
    }
}

impl RecordBatchStream for DecodingStream {
    fn schema(&self) -> Arc<Schema> {
        Arc::clone(&self.schema)
    }
}

impl DecodingStream {
    // Helper to spawn the async task cleanly
    fn spawn_decode_task(&mut self, batch: RecordBatch) {
        let fut = decode_batch(
            batch,
            Arc::clone(&self.schema),
            std::mem::take(&mut self.decode_tasks),
            self.baseline_metrics.elapsed_compute().clone(),
        );
        self.decoding_future = Some(Box::pin(fut));
    }
}

async fn decode_batch(
    batch: RecordBatch,
    schema_captured: Arc<Schema>,
    mut decode_tasks: Vec<DecodeBatchTask>,
    timer: Time,
) -> DFResult<DecodedBatch> {
    let timer = timer.timer();
    let mut final_arrays: Vec<ArrayRef> = Vec::with_capacity(decode_tasks.len());

    for task in &mut decode_tasks {
        final_arrays.push(match task {
            DecodeBatchTask::Retain { src_idx } => Arc::clone(batch.column(*src_idx)),
            DecodeBatchTask::Decode { src_idx, decoder } => {
                decoder.decode(batch.column(*src_idx)).await?
            }
            DecodeBatchTask::Evaluate { src_idx, evaluator } => {
                evaluator.evaluate(batch.column(*src_idx)).await?
            }
        });
    }
    drop(timer);

    let batch = RecordBatch::try_new(schema_captured, final_arrays)?;
    Ok((batch, decode_tasks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{BooleanArray, StringArray, UInt32Array};
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::common::ScalarValue;
    use datafusion::datasource::memory::{DataSourceExec, MemorySourceConfig};
    use datafusion::execution::config::SessionConfig;
    use datafusion::logical_expr::{ColumnarValue, Operator, Volatility, create_udf};
    use datafusion::physical_expr::expressions::{binary, lit};
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::execution_plan::replace_children_if_necessary;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::joins::CrossJoinExec;
    use datafusion::physical_plan::union::UnionExec;
    use datafusion::physical_plan::{StatisticsContext, collect, displayable};
    use futures::StreamExt;
    use std::cell::Cell;

    fn three_rows() -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, true),
            Field::new("other", DataType::UInt32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt32Array::from(vec![Some(1), None, Some(9)])),
                Arc::new(UInt32Array::from(vec![4, 5, 6])),
            ],
        )
        .unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// One batch with a single column of the ids `0..rows`.
    fn id_column(name: &str, rows: u32) -> Arc<dyn ExecutionPlan> {
        let field = Field::new(name, DataType::UInt32, false);
        let schema = Arc::new(Schema::new(vec![field]));
        let ids = Arc::new(UInt32Array::from_iter_values(0..rows));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ids]).unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// Decodes `id` into `term` and keeps `other` as `kept`.
    fn decode_exec(input: Arc<dyn ExecutionPlan>) -> Arc<DecodeObjectIdsExec> {
        let decode = create_udf(
            "decode",
            vec![DataType::UInt32],
            DataType::Utf8,
            Volatility::Immutable,
            Arc::new(|ids: &[ColumnarValue]| ids[0].cast_to(&DataType::Utf8, None)),
        );
        let projections = vec![
            ObjectIdDecodingExecProjection::Decode {
                source_column: "id".to_owned(),
                target_column: "term".to_owned(),
            },
            ObjectIdDecodingExecProjection::Column {
                source_column: "other".to_owned(),
                target_column: "kept".to_owned(),
            },
        ];
        Arc::new(
            DecodeObjectIdsExec::try_new(input, projections, Arc::new(decode)).unwrap(),
        )
    }

    /// What [`decode_exec`] becomes when it absorbs a projection of its columns to new names.
    fn absorb_projection(columns: &[(&str, &str)]) -> Option<Arc<dyn ExecutionPlan>> {
        let exec = decode_exec(three_rows());
        let schema = exec.schema();
        let columns = columns
            .iter()
            .map(|(column, name)| (col(column, &schema).unwrap(), name.to_string()));
        let projection =
            ProjectionExec::try_new(columns, Arc::clone(&exec) as _).unwrap();
        exec.try_swapping_with_projection(&projection).unwrap()
    }

    /// The operators of `plan` above its source.
    fn operators(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        let mut operators = plan
            .lines()
            .map(|l| l.trim().to_owned())
            .collect::<Vec<_>>();
        let source = operators.pop().unwrap();
        assert!(source.starts_with("DataSourceExec"), "{plan}");
        operators
    }

    #[tokio::test]
    async fn evaluates_an_expression_in_place_of_the_decoded_column() {
        let exec = decode_exec(three_rows());
        let schema = exec.schema();
        let is_nine = binary(
            col("term", &schema).unwrap(),
            Operator::Eq,
            lit("9"),
            &schema,
        );
        let exec = exec.with_evaluated_columns(&[(0, is_nine.unwrap())]);
        let exec = Arc::new(exec.unwrap()) as Arc<dyn ExecutionPlan>;

        assert_eq!(
            operators(&exec),
            ["DecodeObjectIdsExec: projections=[decode(id) = 9, other as kept]"]
        );
        assert_eq!(exec.schema().field(0).name(), "term = 9");
        let mut reported = Vec::new();
        let report = &mut |expr: &Arc<dyn PhysicalExpr>| {
            reported.push(expr.to_string());
            Ok(TreeNodeRecursion::Continue)
        };
        exec.apply_expressions(report).unwrap();
        assert_eq!(reported, ["decode(id)@0 = 9"]);
        let batches = collect(exec, Arc::default()).await.unwrap();
        let is_nine = BooleanArray::from(vec![Some(false), None, Some(true)]);
        let kept = UInt32Array::from(vec![4, 5, 6]);
        assert_eq!(
            batches[0].columns(),
            [Arc::new(is_nine) as ArrayRef, Arc::new(kept)]
        );
    }

    #[test]
    fn does_not_evaluate_expressions_on_retained_columns() {
        let exec = decode_exec(three_rows());
        let kept = col("kept", &exec.schema()).unwrap();

        assert!(exec.is_decoded(0) && !exec.is_decoded(1));
        assert!(exec.with_evaluated_columns(&[(1, kept)]).is_err());
    }

    #[test]
    fn absorbs_a_projection_that_reorders_and_renames() {
        let plan = absorb_projection(&[("kept", "x"), ("term", "y")]).unwrap();

        assert_eq!(
            operators(&plan),
            ["DecodeObjectIdsExec: projections=[other as x, decode(id) as y]"]
        );
    }

    #[tokio::test]
    async fn drops_columns_that_are_not_needed_before_decoding() {
        let plan = absorb_projection(&[("term", "term")]).unwrap();

        assert_eq!(
            operators(&plan),
            [
                "DecodeObjectIdsExec: projections=[decode(id) as term]",
                "ProjectionExec: expr=[id@0 as id]",
            ]
        );
        let batches = collect(plan, Arc::default()).await.unwrap();
        let terms = StringArray::from(vec![Some("1"), None, Some("9")]);
        assert_eq!(batches[0].columns(), [Arc::new(terms) as ArrayRef]);
    }

    #[test]
    fn is_replaced_by_a_projection_that_needs_no_decoded_column() {
        let kept = absorb_projection(&[("kept", "x")]).unwrap();
        assert_eq!(operators(&kept), ["ProjectionExec: expr=[other@1 as x]"]);

        let no_columns = absorb_projection(&[]).unwrap();
        assert_eq!(operators(&no_columns), ["ProjectionExec: expr=[]"]);
    }

    #[test]
    fn does_not_absorb_a_projection_that_needs_a_decoded_column_twice() {
        assert!(absorb_projection(&[("term", "x"), ("term", "y")]).is_none());
        assert!(
            absorb_projection(&[("kept", "x"), ("kept", "y"), ("term", "z")]).is_some()
        );
    }

    #[test]
    fn does_not_absorb_a_projection_that_computes() {
        let exec = decode_exec(three_rows());
        let schema = exec.schema();
        let sum = binary(
            col("kept", &schema).unwrap(),
            Operator::Plus,
            lit(1u32),
            &schema,
        );
        let projection = ProjectionExec::try_new(
            [(sum.unwrap(), "sum".to_owned())],
            Arc::clone(&exec) as _,
        )
        .unwrap();

        assert!(
            exec.try_swapping_with_projection(&projection)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn keeps_its_properties_while_those_of_its_input_stay_the_same() {
        let exec = decode_exec(three_rows()) as Arc<dyn ExecutionPlan>;
        let with_input = |input: Arc<dyn ExecutionPlan>| {
            replace_children_if_necessary(Arc::clone(&exec), vec![input]).unwrap()
        };

        let same = with_input(three_rows());
        assert!(Arc::ptr_eq(same.properties(), exec.properties()));
        assert!(!Arc::ptr_eq(same.children()[0], exec.children()[0]));

        let input = three_rows();
        let schema = input.schema();
        let other = col("other", &schema).unwrap();
        let by_other = LexOrdering::from([PhysicalSortExpr::new_default(other)]);
        let rows = MemorySourceConfig::try_new(&[vec![]], schema, None)
            .and_then(|source| source.try_with_sort_information(vec![by_other]));
        let sorted = with_input(DataSourceExec::from_data_source(rows.unwrap()));
        assert_eq!(sorted.output_ordering().unwrap().to_string(), "kept@1 ASC");

        let is_five = binary(
            col("other", &three_rows().schema()).unwrap(),
            Operator::Eq,
            lit(5u32),
            &three_rows().schema(),
        );
        let filter = FilterExec::try_new(is_five.unwrap(), three_rows()).unwrap();
        let constants = with_input(Arc::new(filter))
            .equivalence_properties()
            .constants();
        assert_eq!(constants[0].expr.to_string(), "kept@1");

        let union = UnionExec::try_new(vec![three_rows(), three_rows()]).unwrap();
        assert_eq!(with_input(union).output_partitioning().partition_count(), 2);
    }

    #[test]
    fn forwards_the_input_row_count() {
        let exec: Arc<dyn ExecutionPlan> = decode_exec(three_rows());

        let statistics = StatisticsContext::new()
            .compute(exec.as_ref(), &StatisticsArgs::new())
            .unwrap();

        assert_eq!(statistics.num_rows, Precision::Exact(3));
    }

    #[test]
    fn drops_the_id_bounds_of_decoded_columns() {
        let ids = |min: u32, max: u32| ColumnStatistics {
            null_count: Precision::Exact(1),
            min_value: Precision::Exact(ScalarValue::UInt32(Some(min))),
            max_value: Precision::Exact(ScalarValue::UInt32(Some(max))),
            distinct_count: Precision::Inexact(2),
            ..ColumnStatistics::new_unknown()
        };
        let input = Statistics {
            num_rows: Precision::Exact(3),
            total_byte_size: Precision::Exact(24),
            column_statistics: vec![ids(1, 9), ids(4, 6)],
        };

        let statistics = decode_exec(three_rows())
            .statistics_from_inputs(&[Arc::new(input)], &StatisticsArgs::new())
            .unwrap();

        assert_eq!(statistics.num_rows, Precision::Exact(3));
        assert_eq!(statistics.total_byte_size, Precision::Absent);
        let decoded = ColumnStatistics {
            null_count: Precision::Exact(1),
            distinct_count: Precision::Inexact(2),
            ..ColumnStatistics::new_unknown()
        };
        assert_eq!(statistics.column_statistics, vec![decoded, ids(4, 6)]);
    }

    #[tokio::test]
    async fn yields_while_decoding_the_output_of_a_join() {
        // One batch per side becomes 1,000 batches of one row.
        let join = CrossJoinExec::new(id_column("id", 1_000), id_column("other", 1));
        let config = SessionConfig::new().with_batch_size(1);
        let context = Arc::new(TaskContext::default().with_session_config(config));
        let mut batches = decode_exec(Arc::new(join)).execute(0, context).unwrap();

        let decoded = Cell::new(0);
        let decode_all = async {
            while let Some(batch) = batches.next().await {
                assert_eq!(batch.unwrap().num_rows(), 1);
                decoded.set(decoded.get() + 1);
            }
        };
        // `join!` polls the second future once the first one yields.
        let ((), decoded_at_first_turn) =
            futures::join!(decode_all, async { decoded.get() });

        assert_eq!(decoded.get(), 1_000);
        assert!(
            (1..1_000).contains(&decoded_at_first_turn),
            "the other future had to wait for {decoded_at_first_turn} batches"
        );
    }
}
