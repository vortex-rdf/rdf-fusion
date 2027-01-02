use datafusion::arrow::array::{ArrayRef, RecordBatch};
use datafusion::arrow::compute::BatchCoalescer;
use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{ColumnStatistics, Statistics, assert_eq_or_internal_err};
use datafusion::config::ConfigOptions;
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
};
use datafusion::physical_expr::equivalence::ProjectionMapping;
use datafusion::physical_expr::expressions::Column as PhysicalColumn;
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::coop::make_cooperative;
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, Time,
};
use datafusion::physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    PlanProperties, StatisticsArgs,
};
use futures::Stream;
use futures::future::BoxFuture;
use rdf_fusion_common::DFResult;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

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
}

#[derive(Clone)]
pub enum DecodeBatchTask {
    Retain {
        src_idx: usize,
    },
    Decode {
        src_idx: usize,
        dest_field: Arc<Field>,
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
    /// Whether this operator reports `maintains_input_order() == [true]`.
    ///
    /// Defaults to `false` to prevent DataFusion's `handle_custom_pushdown` from blindly pushing
    /// a parent `SortExec` down through `DecodeObjectIdsExec` (which changes decoded columns'
    /// types and values). Set to `true` only for top-level decode nodes above the query's global
    /// sort, where no parent `SortExec` exists.
    maintains_input_order: bool,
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
                    let src_idx = input_schema.index_of(source_column_name)?;
                    let input_field = input_schema.field(src_idx);
                    let return_type =
                        decoding_udf.return_field_from_args(ReturnFieldArgs {
                            arg_fields: &[Arc::new(input_field.clone())],
                            scalar_arguments: &[],
                        })?;
                    let dest_field = Arc::new(
                        return_type
                            .as_ref()
                            .clone()
                            .with_name(target_column_name.clone()),
                    );
                    fields.push(Arc::clone(&dest_field));
                    mapping_exprs.push((
                        Arc::new(ScalarFunctionExpr::new(
                            decoding_udf.name(),
                            Arc::clone(&decoding_udf),
                            vec![Arc::new(PhysicalColumn::new(
                                source_column_name,
                                src_idx,
                            ))],
                            dest_field,
                            Arc::clone(&default_config),
                        )),
                        target_column_name.clone(),
                    ));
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
            maintains_input_order: false,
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
            ObjectIdDecodingExecProjection::Decode { .. } => None,
        }
    }

    /// Returns a clone of this operator with `maintains_input_order` set to the given value.
    pub fn with_maintains_input_order(&self, maintains_input_order: bool) -> Self {
        let mut cloned = self.clone();
        cloned.maintains_input_order = maintains_input_order;
        cloned
    }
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
        vec![self.maintains_input_order]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // When preserving the order of a top-level sorted stream, do not invite
        // `EnforceDistribution` to insert a round-robin repartition above the sort.
        vec![!self.maintains_input_order]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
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
        let mut new_plan = DecodeObjectIdsExec::try_new(
            children.swap_remove(0),
            self.projections.clone(),
            Arc::clone(&self.decoding_udf),
        )?;
        new_plan.metrics = self.metrics.clone();
        new_plan.maintains_input_order = self.maintains_input_order;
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
        for (dest_idx, proj) in self.projections.iter().enumerate() {
            match proj {
                ObjectIdDecodingExecProjection::Column {
                    source_column: source_column_name,
                    ..
                } => {
                    let src_idx = input_schema.index_of(source_column_name).unwrap();
                    decode_tasks.push(DecodeBatchTask::Retain { src_idx });
                }
                ObjectIdDecodingExecProjection::Decode {
                    source_column: source_column_name,
                    ..
                } => {
                    let src_idx = input_schema.index_of(source_column_name).unwrap();
                    let dest_field = Arc::new(self.schema.field(dest_idx).clone());
                    decode_tasks.push(DecodeBatchTask::Decode {
                        src_idx,
                        dest_field,
                    });
                }
            }
        }

        let target_batch_size = context.session_config().batch_size();
        let coalescer = BatchCoalescer::new(Arc::clone(&input_schema), target_batch_size);

        let stream = DecodingStream {
            input: input_stream,
            coalescer,
            schema: Arc::clone(&self.schema),
            input_schema,
            decode_tasks,
            decoding_udf: Arc::clone(&self.decoding_udf),
            config_options: Arc::clone(context.session_config().options()),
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

pub struct DecodingStream {
    input: SendableRecordBatchStream,
    coalescer: BatchCoalescer,

    // Captured execution context
    schema: Arc<Schema>,
    input_schema: Arc<Schema>,
    decode_tasks: Vec<DecodeBatchTask>,
    decoding_udf: Arc<ScalarUDF>,
    config_options: Arc<ConfigOptions>,
    baseline_metrics: BaselineMetrics,

    // State machine for async processing
    decoding_future: Option<BoxFuture<'static, DFResult<RecordBatch>>>,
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
                    Poll::Ready(result) => break Poll::Ready(Some(result)),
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
            Arc::clone(&self.input_schema),
            self.decode_tasks.clone(),
            Arc::clone(&self.decoding_udf),
            Arc::clone(&self.config_options),
            self.baseline_metrics.elapsed_compute().clone(),
        );
        self.decoding_future = Some(Box::pin(fut));
    }
}

async fn decode_batch(
    batch: RecordBatch,
    schema_captured: Arc<Schema>,
    input_schema_captured: Arc<Schema>,
    decode_tasks: Vec<DecodeBatchTask>,
    decoding_udf: Arc<ScalarUDF>,
    config_options: Arc<ConfigOptions>,
    timer: Time,
) -> DFResult<RecordBatch> {
    let timer = timer.timer();
    let mut final_arrays: Vec<ArrayRef> = Vec::with_capacity(decode_tasks.len());

    for task in decode_tasks {
        match task {
            DecodeBatchTask::Retain { src_idx } => {
                final_arrays.push(Arc::clone(batch.column(src_idx)));
            }
            DecodeBatchTask::Decode {
                src_idx,
                dest_field,
            } => {
                let col_array = batch.column(src_idx);
                let args = ScalarFunctionArgs {
                    args: vec![ColumnarValue::Array(Arc::clone(col_array))],
                    arg_fields: vec![Arc::new(
                        input_schema_captured.field(src_idx).clone(),
                    )],
                    number_rows: batch.num_rows(),
                    return_field: dest_field,
                    config_options: Arc::clone(&config_options),
                };

                let result = match decoding_udf.as_async() {
                    None => decoding_udf.invoke_with_args(args)?,
                    Some(async_udf) => async_udf.invoke_async_with_args(args).await?,
                };

                final_arrays.push(result.into_array(batch.num_rows())?);
            }
        }
    }
    drop(timer);

    RecordBatch::try_new(schema_captured, final_arrays).map_err(|e| e.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::UInt32Array;
    use datafusion::arrow::datatypes::DataType;
    use datafusion::common::ScalarValue;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::config::SessionConfig;
    use datafusion::logical_expr::{Volatility, create_udf};
    use datafusion::physical_plan::StatisticsContext;
    use datafusion::physical_plan::joins::CrossJoinExec;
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
