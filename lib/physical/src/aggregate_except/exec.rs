use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, RecordBatch, UInt64Array};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::compute::{concat, filter_record_batch, take_arrays};
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{Statistics, internal_err};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{EmitTo, GroupsAccumulator};
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, GroupsAccumulatorAdapter, Partitioning,
    PhysicalExpr,
};
use datafusion::physical_plan::aggregates::group_values::{
    GroupValues, new_group_values,
};
use datafusion::physical_plan::aggregates::order::GroupClustering;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet, RecordOutput,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    StatisticsArgs,
};
use futures::{TryStreamExt, stream};
use itertools::Itertools;
use rdf_fusion_common::DFResult;
use std::iter::{once, zip};
use std::mem;
use std::sync::Arc;

/// Aggregates, for each group, all rows except those that are listed for the group.
///
/// SPARQL queries ask for this with `FILTER NOT EXISTS`. This one asks for the average price of all
/// products without a feature:
///
/// ```sparql
/// SELECT ?feature (AVG(?price) AS ?averagePrice) {
///   { SELECT DISTINCT ?feature { ?product :feature ?feature } }
///   ?offer :product ?product ; :price ?price .
///   FILTER NOT EXISTS { ?product :feature ?feature }
/// }
/// GROUP BY ?feature
/// ```
///
/// Filtering all pairs of a feature and an offer takes one step per pair. This operator computes
/// the states of the aggregates only once per key of the rows, which is the product here, and
/// merges them into a tree. The products between the listed ones of a feature form ranges, and the
/// tree holds the states of each range in a few nodes.
///
/// Compared to subtracting the listed rows from the aggregate of all rows, this works for every
/// aggregate and does not lose precision.
#[derive(Debug, Clone)]
pub struct AggregateExceptExec {
    groups: Arc<dyn ExecutionPlan>,
    rows: Arc<dyn ExecutionPlan>,
    excluded: Arc<dyn ExecutionPlan>,
    group_by: Vec<usize>,
    group_keys: Vec<usize>,
    aggregates: Vec<Arc<AggregateFunctionExpr>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl AggregateExceptExec {
    /// Creates a new [`AggregateExceptExec`].
    ///
    /// - `groups` has the columns `group_by` and `group_keys`. Each of its rows adds all rows that
    ///   are not listed for its keys to its group.
    /// - `rows` has the keys of the rows, followed by the states of the `aggregates`. This is the
    ///   output of a partial aggregate that groups the rows by these keys.
    /// - `excluded` has the keys of a group, followed by the keys of rows that the group leaves out.
    ///   As in a join, NULL is not equal to any key.
    /// - `schema` has the columns `group_by`, followed by the results of the `aggregates`.
    pub fn new(
        groups: Arc<dyn ExecutionPlan>,
        rows: Arc<dyn ExecutionPlan>,
        excluded: Arc<dyn ExecutionPlan>,
        group_by: Vec<usize>,
        group_keys: Vec<usize>,
        aggregates: Vec<Arc<AggregateFunctionExpr>>,
        schema: SchemaRef,
    ) -> Self {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        );
        Self {
            groups,
            rows,
            excluded,
            group_by,
            group_keys,
            aggregates,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// The keys of a group, followed by the keys of rows that the group leaves out.
    pub fn excluded(&self) -> &Arc<dyn ExecutionPlan> {
        &self.excluded
    }

    /// For each column of [`Self::excluded`], the input and its column that it must equal.
    pub fn keys(&self) -> impl Iterator<Item = (&Arc<dyn ExecutionPlan>, usize)> {
        let group_keys = self.group_keys.iter().map(|key| (&self.groups, *key));
        group_keys.chain((0..self.num_row_keys()).map(|key| (&self.rows, key)))
    }

    fn num_row_keys(&self) -> usize {
        self.excluded.schema().fields().len() - self.group_keys.len()
    }

    async fn aggregate(
        self,
        groups: SendableRecordBatchStream,
        rows: SendableRecordBatchStream,
        excluded: SendableRecordBatchStream,
        reservation: MemoryReservation,
        metrics: BaselineMetrics,
    ) -> DFResult<RecordBatch> {
        let (row_keys, tree) = self.read_rows(rows, &reservation, &metrics).await?;
        let excluded = self
            .read_excluded(excluded, row_keys, tree.num_leaves, &reservation, &metrics)
            .await?;
        self.merge_remaining(groups, excluded, &tree, &reservation, &metrics)
            .await
    }

    /// Merges the states that belong to the same key. Returns the keys and the tree of their states.
    async fn read_rows(
        &self,
        mut rows: SendableRecordBatchStream,
        reservation: &MemoryReservation,
        metrics: &BaselineMetrics,
    ) -> DFResult<(Box<dyn GroupValues>, StateTree)> {
        let num_keys = self.num_row_keys();
        let mut keys = new_keys(&rows.schema(), &(0..num_keys).collect::<Vec<_>>())?;
        let mut states = Accumulators::try_new(&self.aggregates)?;
        while let Some(batch) = rows.try_next().await? {
            let _timer = metrics.elapsed_compute().timer();
            let (key_columns, state_columns) = batch.columns().split_at(num_keys);
            let leaves = intern(&mut keys, key_columns)?;
            states.merge(state_columns, &leaves, keys.len())?;
            reservation.try_resize(keys.size() + states.size())?;
        }

        let _timer = metrics.elapsed_compute().timer();
        let tree = StateTree::try_new(&self.aggregates, states.take()?, keys.len())?;
        reservation.try_resize(keys.size() + tree.size())?;
        Ok((keys, tree))
    }

    /// Looks up which of the first `num_rows` of the `row_keys` each group leaves out.
    async fn read_excluded(
        &self,
        mut excluded: SendableRecordBatchStream,
        mut row_keys: Box<dyn GroupValues>,
        num_rows: usize,
        reservation: &MemoryReservation,
        metrics: &BaselineMetrics,
    ) -> DFResult<Excluded> {
        let num_group_keys = self.group_keys.len();
        let columns = (0..num_group_keys).collect::<Vec<_>>();
        let mut group_keys = new_keys(&excluded.schema(), &columns)?;
        let mut rows = Vec::<Vec<usize>>::new();
        let size = reservation.size() - row_keys.size();
        let mut num_pairs = 0;
        while let Some(batch) = excluded.try_next().await? {
            let _timer = metrics.elapsed_compute().timer();
            let (group_columns, row_columns) = batch.columns().split_at(num_group_keys);
            let pairs = zip(
                intern(&mut group_keys, group_columns)?,
                // Keys that the operator does not aggregate get higher positions.
                intern(&mut row_keys, row_columns)?,
            );
            rows.resize_with(group_keys.len(), Vec::new);
            let nulls = batch.columns().iter().fold(None, |nulls, column| {
                NullBuffer::union(nulls.as_ref(), column.logical_nulls().as_ref())
            });
            for (pair, (group, row)) in pairs.enumerate() {
                let has_null = nulls.as_ref().is_some_and(|nulls| nulls.is_null(pair));
                if row < num_rows && !has_null {
                    rows[group].push(row);
                    num_pairs += 1;
                }
            }
            reservation.try_resize(
                size + row_keys.size()
                    + group_keys.size()
                    + rows.len() * size_of::<Vec<usize>>()
                    + num_pairs * size_of::<usize>(),
            )?;
        }

        let _timer = metrics.elapsed_compute().timer();
        for rows in &mut rows {
            rows.sort_unstable();
            rows.dedup();
        }
        Ok(Excluded { group_keys, rows })
    }

    /// Merges the states of the rows that remain for each group.
    async fn merge_remaining(
        &self,
        mut groups: SendableRecordBatchStream,
        mut excluded: Excluded,
        tree: &StateTree,
        reservation: &MemoryReservation,
        metrics: &BaselineMetrics,
    ) -> DFResult<RecordBatch> {
        let mut group_values = new_keys(&groups.schema(), &self.group_by)?;
        let mut results = Accumulators::try_new(&self.aggregates)?;
        let mut has_rows = Vec::new();
        let size = reservation.size();
        while let Some(batch) = groups.try_next().await? {
            let _timer = metrics.elapsed_compute().timer();
            let keys = batch.project(&self.group_keys)?;
            let keys = intern(&mut excluded.group_keys, keys.columns())?;
            let groups = batch.project(&self.group_by)?;
            let groups = intern(&mut group_values, groups.columns())?;
            has_rows.resize(group_values.len(), false);

            // The nodes that are still to be merged, and the group of each.
            let (mut nodes, mut node_groups) = (Vec::new(), Vec::new());
            for (key, group) in zip(keys, groups) {
                let mut start = 0;
                for end in excluded
                    .of(key)
                    .iter()
                    .copied()
                    .chain(once(tree.num_leaves))
                {
                    tree.find_nodes(start, end, &mut nodes);
                    start = end + 1;
                }
                has_rows[group] |= nodes.len() > node_groups.len();
                node_groups.resize(nodes.len(), group);
                if nodes.len() >= MAX_PENDING_NODES {
                    let states = tree.take(mem::take(&mut nodes))?;
                    results.merge(&states, &node_groups, group_values.len())?;
                    node_groups.clear();
                }
            }
            // This also makes room for groups without any node.
            results.merge(&tree.take(nodes)?, &node_groups, group_values.len())?;
            reservation.try_resize(size + group_values.size() + results.size())?;
        }

        let _timer = metrics.elapsed_compute().timer();
        if group_values.is_empty() {
            return Ok(RecordBatch::new_empty(self.schema()));
        }
        let mut columns = group_values.emit(EmitTo::All)?;
        columns.extend(results.evaluate()?);
        let batch = RecordBatch::try_new(self.schema(), columns)?;
        Ok(filter_record_batch(&batch, &BooleanArray::from(has_rows))?)
    }
}

/// The number of nodes from which on their states are merged, which bounds the memory they take.
const MAX_PENDING_NODES: usize = 64 * 1024;

/// The rows that each group leaves out.
struct Excluded {
    group_keys: Box<dyn GroupValues>,
    /// For each of the `group_keys`, the positions of the rows in ascending order.
    rows: Vec<Vec<usize>>,
}

impl Excluded {
    fn of(&self, group_key: usize) -> &[usize] {
        // Keys that are not listed get higher positions.
        self.rows.get(group_key).map_or(&[], Vec::as_slice)
    }
}

/// Creates a table that gives each distinct key in the `columns` a position, starting with 0.
fn new_keys(schema: &Schema, columns: &[usize]) -> DFResult<Box<dyn GroupValues>> {
    new_group_values(Arc::new(schema.project(columns)?), &GroupClustering::None)
}

/// Returns the position of each of the given keys, and adds those that are new.
fn intern(keys: &mut Box<dyn GroupValues>, columns: &[ArrayRef]) -> DFResult<Vec<usize>> {
    let mut positions = Vec::new();
    keys.intern(columns, &mut positions)?;
    Ok(positions)
}

/// The accumulators of several aggregates, each with the number of columns of its state.
///
/// The columns of all states form one table.
struct Accumulators(Vec<(Box<dyn GroupsAccumulator>, usize)>);

impl Accumulators {
    fn try_new(aggregates: &[Arc<AggregateFunctionExpr>]) -> DFResult<Self> {
        let accumulators = aggregates.iter().map(|aggregate| {
            let accumulator = if aggregate.groups_accumulator_supported() {
                aggregate.create_groups_accumulator()?
            } else {
                let aggregate = Arc::clone(aggregate);
                let create = move || aggregate.create_accumulator();
                Box::new(GroupsAccumulatorAdapter::new(create))
            };
            Ok((accumulator, aggregate.state_fields()?.len()))
        });
        Ok(Self(accumulators.collect::<DFResult<_>>()?))
    }

    /// Merges each row of `states` into the state of its group.
    fn merge(
        &mut self,
        mut states: &[ArrayRef],
        groups: &[usize],
        num_groups: usize,
    ) -> DFResult<()> {
        for (accumulator, num_columns) in &mut self.0 {
            let (state, others) = states.split_at(*num_columns);
            accumulator.merge_batch(state, groups, num_groups)?;
            states = others;
        }
        Ok(())
    }

    /// Takes the states of all groups out of the accumulators.
    fn take(&mut self) -> DFResult<Vec<ArrayRef>> {
        let states = self
            .0
            .iter_mut()
            .map(|(accumulator, _)| accumulator.state(EmitTo::All));
        Ok(states.collect::<DFResult<Vec<_>>>()?.concat())
    }

    fn evaluate(&mut self) -> DFResult<Vec<ArrayRef>> {
        let results = self.0.iter_mut();
        results
            .map(|(accumulator, _)| accumulator.evaluate(EmitTo::All))
            .collect()
    }

    fn size(&self) -> usize {
        self.0
            .iter()
            .map(|(accumulator, _)| accumulator.size())
            .sum()
    }
}

/// The merged states of ranges of rows, arranged as a binary tree.
///
/// The leaves are the states of the single rows. In each level above, a node has the merged states
/// of two neighbors of the level below. If a level has an odd number of nodes, the last one has no
/// parent.
struct StateTree {
    num_leaves: usize,
    /// The columns of the states of all nodes, level by level, starting with the leaves.
    states: Vec<ArrayRef>,
}

impl StateTree {
    fn try_new(
        aggregates: &[Arc<AggregateFunctionExpr>],
        leaves: Vec<ArrayRef>,
        num_leaves: usize,
    ) -> DFResult<Self> {
        let mut levels = vec![leaves];
        let mut num_nodes = num_leaves / 2;
        while num_nodes > 0 {
            let children = levels[levels.len() - 1]
                .iter()
                .map(|states| states.slice(0, 2 * num_nodes))
                .collect::<Vec<_>>();
            let parents = (0..2 * num_nodes)
                .map(|child| child / 2)
                .collect::<Vec<_>>();
            let mut nodes = Accumulators::try_new(aggregates)?;
            nodes.merge(&children, &parents, num_nodes)?;
            levels.push(nodes.take()?);
            num_nodes /= 2;
        }
        let states = (0..levels[0].len()).map(|column| {
            let levels = levels.iter().map(|states| states[column].as_ref());
            concat(&levels.collect::<Vec<_>>())
        });
        Ok(Self {
            num_leaves,
            states: states.collect::<Result<_, _>>()?,
        })
    }

    /// Appends the nodes that together have exactly the leaves from `start` to before `end`.
    fn find_nodes(&self, mut start: usize, mut end: usize, nodes: &mut Vec<u64>) {
        let (mut first_node, mut num_nodes) = (0, self.num_leaves);
        while start < end {
            // A right child at the start and a left child at the end do not share their parent with
            // another node of the range.
            if start % 2 == 1 {
                nodes.push((first_node + start) as u64);
                start += 1;
            }
            if end % 2 == 1 {
                end -= 1;
                nodes.push((first_node + end) as u64);
            }
            (start, end) = (start / 2, end / 2);
            first_node += num_nodes;
            num_nodes /= 2;
        }
    }

    /// The states of the given nodes.
    fn take(&self, nodes: Vec<u64>) -> DFResult<Vec<ArrayRef>> {
        Ok(take_arrays(&self.states, &UInt64Array::from(nodes), None)?)
    }

    fn size(&self) -> usize {
        self.states
            .iter()
            .map(|states| states.get_array_memory_size())
            .sum()
    }
}

impl DisplayAs for AggregateExceptExec {
    fn fmt_as(
        &self,
        _t: DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        let schema = self.groups.schema();
        let names = |columns: &[usize]| {
            let names = columns
                .iter()
                .map(|column| format!("{}@{column}", schema.field(*column).name()));
            names.collect::<Vec<_>>().join(", ")
        };
        write!(
            f,
            "AggregateExceptExec: gby=[{}], aggr=[{}], keys=[{}]",
            names(&self.group_by),
            self.aggregates
                .iter()
                .map(|aggregate| aggregate.name())
                .format(", "),
            names(&self.group_keys),
        )
    }
}

impl ExecutionPlan for AggregateExceptExec {
    fn name(&self) -> &str {
        "AggregateExceptExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition; 3]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.groups, &self.rows, &self.excluded]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let Ok([groups, rows, excluded]) = <[_; 3]>::try_from(children) else {
            return internal_err!("AggregateExceptExec has three children");
        };
        Ok(Arc::new(Self::new(
            groups,
            rows,
            excluded,
            self.group_by.clone(),
            self.group_keys.clone(),
            self.aggregates.clone(),
            self.schema(),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let reservation =
            MemoryConsumer::new("AggregateExceptExec").register(context.memory_pool());
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let batch_size = context.session_config().batch_size();
        let result = self.clone().aggregate(
            self.groups.execute(partition, Arc::clone(&context))?,
            self.rows.execute(partition, Arc::clone(&context))?,
            self.excluded.execute(partition, context)?,
            reservation,
            metrics.clone(),
        );
        let batches = stream::once(result).map_ok(move |result| {
            let metrics = metrics.clone();
            let offsets = (0..result.num_rows()).step_by(batch_size);
            stream::iter(offsets.map(move |offset| {
                let num_rows = batch_size.min(result.num_rows() - offset);
                Ok(result.slice(offset, num_rows).record_output(&metrics))
            }))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            batches.try_flatten(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn child_stats_requests(&self, _partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(None), ChildStats::Skip, ChildStats::Skip]
    }

    /// Groups without any remaining row are missing, and a group may have several rows of `groups`.
    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DFResult<Arc<Statistics>> {
        let num_rows = input_stats[0].num_rows.to_inexact();
        let statistics = Statistics::new_unknown(&self.schema()).with_num_rows(num_rows);
        Ok(Arc::new(statistics))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{AsArray, Int64Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::TaskContext;
    use datafusion::functions_aggregate::count::count_udaf;
    use datafusion::functions_aggregate::sum::sum_udaf;
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::col;
    use datafusion::physical_plan::aggregates::{
        AggregateExec, AggregateMode, PhysicalGroupBy,
    };
    use datafusion::physical_plan::collect;
    use std::collections::{BTreeMap, HashSet};

    /// A row with two nullable columns.
    type Pair = (Option<i64>, Option<i64>);

    /// The sum and the number of the values of each group.
    type Aggregates = BTreeMap<Option<i64>, (i64, i64)>;

    /// An input with the columns `names`, split into batches of `batch_size` rows.
    fn input(
        names: [&str; 2],
        rows: &[Pair],
        batch_size: usize,
    ) -> Arc<dyn ExecutionPlan> {
        let fields = names.map(|name| Field::new(name, DataType::Int64, true));
        let schema = Arc::new(Schema::new(fields.to_vec()));
        let batches = rows
            .chunks(batch_size)
            .map(|rows| {
                let first = rows.iter().map(|row| row.0).collect::<Int64Array>();
                let second = rows.iter().map(|row| row.1).collect::<Int64Array>();
                let columns = vec![Arc::new(first) as _, Arc::new(second) as _];
                RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
            })
            .collect::<Vec<_>>();
        MemorySourceConfig::try_new_exec(&[batches], schema, None).unwrap()
    }

    /// Sums and counts the values of each group, given the `groups` with their keys, the `rows`
    /// with their keys and values, and the `excluded` pairs of a group's key and a row's key.
    async fn aggregate(groups: &[Pair], rows: &[Pair], excluded: &[Pair]) -> Aggregates {
        let rows = input(["row_key", "value"], rows, 7);
        let value = || vec![col("value", &rows.schema()).unwrap()];
        let aggregates = [
            AggregateExprBuilder::new(sum_udaf(), value()).alias("sum"),
            AggregateExprBuilder::new(count_udaf(), value()).alias("count"),
        ]
        .map(|aggregate| Arc::new(aggregate.schema(rows.schema()).build().unwrap()));
        let row_key = col("row_key", &rows.schema()).unwrap();
        let schema = rows.schema();
        let states = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(row_key, "row_key".to_owned())]),
            aggregates.to_vec(),
            vec![None, None],
            rows,
            schema,
        )
        .unwrap();

        let schema = Schema::new(vec![
            Field::new("group", DataType::Int64, true),
            Field::new("sum", DataType::Int64, true),
            Field::new("count", DataType::Int64, false),
        ]);
        let plan = AggregateExceptExec::new(
            input(["group", "group_key"], groups, 3),
            Arc::new(states),
            input(["group_key", "row_key"], excluded, 5),
            vec![0],
            vec![1],
            aggregates.to_vec(),
            Arc::new(schema),
        );

        let mut result = Aggregates::new();
        for batch in collect(Arc::new(plan), Arc::new(TaskContext::default()))
            .await
            .unwrap()
        {
            let groups = batch.column(0).as_primitive::<Int64Type>();
            let sums = batch.column(1).as_primitive::<Int64Type>();
            let counts = batch.column(2).as_primitive::<Int64Type>();
            for (row, group) in groups.iter().enumerate() {
                let aggregates = (sums.value(row), counts.value(row));
                let previous = result.insert(group, aggregates);
                assert_eq!(previous, None, "the group {group:?} is returned twice");
            }
        }
        result
    }

    /// The same as [`aggregate`], computed from all pairs of a group and a row.
    fn aggregate_pairs(groups: &[Pair], rows: &[Pair], excluded: &[Pair]) -> Aggregates {
        let excluded = excluded
            .iter()
            .filter_map(|(group, row)| Some((Some((*group)?), Some((*row)?))))
            .collect::<HashSet<Pair>>();
        let mut result = Aggregates::new();
        for (group, group_key) in groups {
            for (row_key, value) in rows {
                if !excluded.contains(&(*group_key, *row_key)) {
                    let (sum, count) = result.entry(*group).or_default();
                    *sum += value.unwrap();
                    *count += 1;
                }
            }
        }
        result
    }

    fn pairs<const N: usize>(pairs: [(i64, i64); N]) -> [Pair; N] {
        pairs.map(|(first, second)| (Some(first), Some(second)))
    }

    #[tokio::test]
    async fn test_each_group_leaves_out_its_listed_rows() {
        let groups = pairs([(1, 1), (2, 2), (3, 3)]);
        let rows = pairs([(10, 1), (20, 4), (10, 2), (30, 8)]);
        let excluded = pairs([(1, 10), (2, 30), (2, 20)]);
        assert_eq!(
            aggregate(&groups, &rows, &excluded).await,
            BTreeMap::from([(Some(1), (12, 2)), (Some(2), (3, 2)), (Some(3), (15, 4))])
        );
    }

    #[tokio::test]
    async fn test_a_group_without_remaining_rows_is_missing() {
        let groups = pairs([(1, 1), (2, 2)]);
        let rows = pairs([(10, 1), (20, 4)]);
        let excluded = pairs([(1, 10), (1, 20), (2, 10)]);
        assert_eq!(
            aggregate(&groups, &rows, &excluded).await,
            BTreeMap::from([(Some(2), (4, 1))])
        );
        assert_eq!(aggregate(&groups, &[], &excluded).await, BTreeMap::new());
        assert_eq!(aggregate(&[], &rows, &excluded).await, BTreeMap::new());
    }

    /// As in the anti join that this operator replaces, NULL is not equal to NULL.
    #[tokio::test]
    async fn test_null_keys_exclude_nothing() {
        let groups = [(Some(1), Some(1)), (Some(2), None), (None, Some(3))];
        let rows = [(Some(10), Some(1)), (None, Some(2)), (Some(20), Some(4))];
        let excluded = [
            (Some(1), Some(10)),
            (Some(1), None),
            (None, Some(10)),
            (None, None),
            (Some(3), Some(20)),
        ];
        assert_eq!(
            aggregate(&groups, &rows, &excluded).await,
            BTreeMap::from([(None, (3, 2)), (Some(1), (6, 2)), (Some(2), (7, 3))])
        );
    }

    /// The excluded pairs come from a pattern that knows neither the groups nor the rows.
    #[tokio::test]
    async fn test_unknown_and_repeated_pairs_change_nothing() {
        let groups = pairs([(1, 1), (2, 2)]);
        let rows = pairs([(10, 1), (20, 4)]);
        let excluded = pairs([(1, 99), (99, 10), (99, 99), (2, 20), (2, 20)]);
        assert_eq!(
            aggregate(&groups, &rows, &excluded).await,
            BTreeMap::from([(Some(1), (5, 2)), (Some(2), (1, 1))])
        );
    }

    /// Each of the group's keys pairs the group with all rows.
    #[tokio::test]
    async fn test_a_group_with_several_keys_counts_rows_repeatedly() {
        let groups = pairs([(1, 1), (1, 2), (1, 2), (2, 3)]);
        let rows = pairs([(10, 1), (20, 4)]);
        let excluded = pairs([(1, 10), (2, 20)]);
        assert_eq!(
            aggregate(&groups, &rows, &excluded).await,
            BTreeMap::from([(Some(1), (4 + 1 + 1, 3)), (Some(2), (5, 2))])
        );
    }

    #[tokio::test]
    async fn test_any_number_of_rows_and_any_excluded_ranges() {
        // Repeats each value for a while, which leaves ranges of various lengths.
        let mut state = 1_i64;
        let mut random = |below: i64| {
            state = (state * 1_103_515_245 + 12_345) % (1 << 31);
            (state >> 16) % below
        };
        for num_rows in 0..40 {
            let groups = (0..12)
                .map(|group| (group / 2, group))
                .map(some)
                .collect::<Vec<_>>();
            let rows = (0..num_rows)
                .map(|row| some((row - random(3).min(row), random(1_000))))
                .collect::<Vec<_>>();
            let mut excluded = Vec::new();
            for group in 0..12 {
                let mut row = 0;
                while row < num_rows {
                    let end = row + 1 + random(8);
                    if random(2) == 0 {
                        excluded.extend((row..end).map(|row| some((group, row))));
                    }
                    row = end;
                }
            }
            assert_eq!(
                aggregate(&groups, &rows, &excluded).await,
                aggregate_pairs(&groups, &rows, &excluded),
                "{num_rows} rows"
            );
        }
    }

    fn some((first, second): (i64, i64)) -> Pair {
        (Some(first), Some(second))
    }
}
