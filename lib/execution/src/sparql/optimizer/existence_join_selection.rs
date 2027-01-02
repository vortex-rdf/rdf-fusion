use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::common::{JoinSide, JoinType, NullEquality, Statistics};
use datafusion::physical_expr::PhysicalExprRef;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_optimizer::join_selection::JoinSelection;
use datafusion::physical_optimizer::optimizer::ConfigOnlyContext;
use datafusion::physical_optimizer::{PhysicalOptimizerContext, PhysicalOptimizerRule};
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::utils::{ColumnIndex, build_join_schema};
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, HashJoinExecBuilder, PartitionMode,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::{
    ExecutionPlan, StatisticsArgs, replace_children_if_necessary,
};
use rdf_fusion_common::DFResult;
use rdf_fusion_physical::aggregate_except::AggregateExceptExec;
use rdf_fusion_physical::object_id::exec::DecodeObjectIdsExec;
use std::sync::Arc;

/// Wraps [`JoinSelection`] and, while `optimizer.join_reordering` is off, first builds each
/// `LeftSemi` and `LeftAnti` hash join on its smaller input.
///
/// rdf-fusion turns join reordering off, because its BGP planner orders the inner joins and picks
/// their build sides. DataFusion plans `FILTER EXISTS`, `FILTER NOT EXISTS` and `MINUS` as
/// `LeftSemi` and `LeftAnti` joins of the outer pattern with the subquery, and a hash join builds
/// on its left input. Without reordering, these joins build their hash table on the outer pattern,
/// however large it is. This rule swaps such a join, as [`JoinSelection`] would with reordering
/// on, when the statistics show that the outer pattern is the larger input.
///
/// A swapped join only needs the rows of the subquery that an outer row can match. If one of the
/// outer triple patterns binds nothing but a join key, such as `?product a <type>`, a `RightSemi`
/// join on a second scan of that pattern can drop the others. The rule adds it if that leaves
/// fewer rows to build on, and compares the outer pattern with these rows.
///
/// An [`AggregateExceptExec`] replaces such a join below an aggregate, and the rule drops rows of its
/// subquery in the same way.
#[derive(Debug, Default)]
pub struct ExistenceJoinSelection(JoinSelection);

impl ExistenceJoinSelection {
    /// Creates a new [`ExistenceJoinSelection`] rule.
    pub fn new() -> Self {
        Self(JoinSelection::new())
    }
}

impl PhysicalOptimizerRule for ExistenceJoinSelection {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        self.optimize_with_context(plan, &ConfigOnlyContext::new(config))
    }

    fn optimize_with_context(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        context: &dyn PhysicalOptimizerContext,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        // With reordering on, `JoinSelection` swaps every join by its statistics.
        let plan = if context.config_options().optimizer.join_reordering {
            plan
        } else {
            plan.transform_up(|plan| {
                build_on_smaller_input(plan, context)?
                    .transform_data(|plan| narrow_excluded_pairs(plan, context))
            })
            .data()?
        };
        self.0.optimize_with_context(plan, context)
    }

    fn name(&self) -> &str {
        self.0.name()
    }

    fn schema_check(&self) -> bool {
        self.0.schema_check()
    }
}

/// Swaps a `LeftSemi` or `LeftAnti` hash join whose left input is larger than its subquery.
fn build_on_smaller_input(
    plan: Arc<dyn ExecutionPlan>,
    context: &dyn PhysicalOptimizerContext,
) -> DFResult<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(join) = plan.downcast_ref::<HashJoinExec>() else {
        return Ok(Transformed::no(plan));
    };
    // As in `JoinSelection`, a null-aware join can only be swapped if it is a `LeftAnti`.
    let swappable = match join.join_type() {
        JoinType::LeftAnti => true,
        JoinType::LeftSemi => !join.null_aware,
        _ => false,
    };
    if !swappable || !join.dynamic_expressions_produced().is_empty() {
        return Ok(Transformed::no(plan));
    }

    let outer = context.compute_statistics(join.left(), &StatisticsArgs::new())?;
    // Rows with a NULL key would be dropped too, so they must not affect the result.
    let ignores_nulls =
        !join.null_aware && join.null_equality() == NullEquality::NullEqualsNothing;
    let keys = if ignores_nulls { join.on() } else { &[] };
    let keys = keys.iter().filter_map(|(outer_key, subquery_key)| {
        let outer_key = outer_key.downcast_ref::<Column>()?;
        Some((join.left(), outer_key.index(), Arc::clone(subquery_key)))
    });
    let (subquery, size) =
        narrow_subquery(join.right(), keys, *join.partition_mode(), context)?;
    if !is_larger(&outer, &size) {
        return Ok(Transformed::no(plan));
    }
    let join = join
        .builder()
        .with_new_children(vec![Arc::clone(join.left()), subquery])?
        .build()?;
    // The statistics of a narrowed subquery lack its size in bytes. By its number of rows alone,
    // `JoinSelection` could partition both inputs, although it would not for the whole subquery.
    let optimizer = &context.config_options().optimizer;
    let fits_into_one_table = size
        .total_byte_size
        .get_value()
        .is_some_and(|bytes| *bytes < optimizer.hash_join_single_partition_threshold);
    let mode = match join.partition_mode() {
        PartitionMode::Auto if fits_into_one_table => PartitionMode::CollectLeft,
        mode => *mode,
    };
    Ok(Transformed::yes(join.swap_inputs(mode)?))
}

/// Drops the pairs that an [`AggregateExceptExec`] leaves out for a group or a row it does not have.
fn narrow_excluded_pairs(
    plan: Arc<dyn ExecutionPlan>,
    context: &dyn PhysicalOptimizerContext,
) -> DFResult<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(aggregate) = plan.downcast_ref::<AggregateExceptExec>() else {
        return Ok(Transformed::no(plan));
    };
    let excluded = aggregate.excluded();
    let schema = excluded.schema();
    let keys = aggregate.keys().zip(schema.fields()).enumerate();
    let keys = keys.map(|(index, ((input, key), field))| {
        (input, key, Arc::new(Column::new(field.name(), index)) as _)
    });
    let (narrowed, _) = narrow_subquery(excluded, keys, PartitionMode::Auto, context)?;
    if Arc::ptr_eq(&narrowed, excluded) {
        return Ok(Transformed::no(plan));
    }
    let mut children: Vec<_> = plan.children().into_iter().cloned().collect();
    children[2] = narrowed;
    replace_children_if_necessary(plan, children).map(Transformed::yes)
}

/// Compares two inputs as [`JoinSelection`] does: by their sizes in bytes if both are known,
/// otherwise by their row counts. Unknown statistics never swap a join.
fn is_larger(left: &Statistics, right: &Statistics) -> bool {
    match (
        left.total_byte_size.get_value(),
        right.total_byte_size.get_value(),
    ) {
        (Some(left), Some(right)) => left > right,
        _ => match (left.num_rows.get_value(), right.num_rows.get_value()) {
            (Some(left), Some(right)) => left > right,
            _ => false,
        },
    }
}

/// Drops rows of the `subquery` that no outer row can match, if that leaves fewer rows to build on.
/// Returns the subquery and the expected size of what has to be built for it.
///
/// Each of the `keys` is a column of an outer plan, and the column of the subquery that must equal it.
/// A row of the subquery with a NULL key must not affect the result.
fn narrow_subquery<'a>(
    subquery: &Arc<dyn ExecutionPlan>,
    keys: impl Iterator<Item = (&'a Arc<dyn ExecutionPlan>, usize, PhysicalExprRef)>,
    mode: PartitionMode,
    context: &dyn PhysicalOptimizerContext,
) -> DFResult<(Arc<dyn ExecutionPlan>, Arc<Statistics>)> {
    let args = StatisticsArgs::new();
    let subquery = Arc::clone(subquery);
    let size = context.compute_statistics(&subquery, &args)?;
    let Some(&rows) = size.num_rows.get_value() else {
        return Ok((subquery, size));
    };

    let mut fewest_rows = rows as f64;
    let mut narrowing = None;
    for (outer, outer_key, subquery_key) in keys {
        let Some(scan) = find_key_scan(outer, outer_key) else {
            continue;
        };
        let scan_size = context.compute_statistics(scan, &args)?;
        let Some(&keys) = scan_size.num_rows.get_value() else {
            continue;
        };
        let distinct_keys = subquery_key
            .downcast_ref::<Column>()
            .and_then(|key| size.column_statistics.get(key.index()))
            .and_then(|key| key.distinct_count.get_value().copied());
        let rows_per_key = distinct_keys.map_or(1.0, |keys| rows as f64 / keys as f64);
        // Dropping the other rows takes a hash table on the keys.
        let narrowed_rows = keys as f64 * (1.0 + rows_per_key);
        if narrowed_rows < fewest_rows {
            fewest_rows = narrowed_rows;
            narrowing = Some((scan, subquery_key, distinct_keys.is_some()));
        }
    }

    let Some((scan, subquery_key, is_estimated)) = narrowing else {
        return Ok((subquery, size));
    };
    // The outer side also executes the scan, which holds state such as its dynamic filters.
    let scan = Arc::clone(scan).reset_state()?;
    let scan_key = Column::new(scan.schema().field(0).name(), 0);
    let on = vec![(Arc::new(scan_key) as _, subquery_key)];
    let narrowed = HashJoinExecBuilder::new(scan, subquery, on, JoinType::RightSemi)
        .with_partition_mode(mode)
        .build_exec()?;
    // Without a distinct count, all of the subquery's rows may remain.
    if !is_estimated {
        return Ok((narrowed, size));
    }
    let share = fewest_rows / rows as f64;
    let size = Statistics::new_unknown(&narrowed.schema())
        .with_num_rows(size.num_rows.with_estimated_selectivity(share))
        .with_total_byte_size(size.total_byte_size.with_estimated_selectivity(share));
    Ok((narrowed, Arc::new(size)))
}

/// Finds the pattern that binds the `column` of `plan` and nothing else, such as `?s a <type>` for
/// `?s`, and returns its scan. With one row per value, it is cheap to scan again.
///
/// Except for NULL, all values that the column has in `plan` are in the scan, because each operator
/// on the way to it takes them from the rows of its input.
fn find_key_scan(
    plan: &Arc<dyn ExecutionPlan>,
    column: usize,
) -> Option<&Arc<dyn ExecutionPlan>> {
    let (input, column) = if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        let projection = join.projection.as_deref();
        find_join_input(
            join.left(),
            join.right(),
            join.join_type(),
            projection,
            column,
        )?
    } else if let Some(join) = plan.downcast_ref::<CrossJoinExec>() {
        find_join_input(join.left(), join.right(), &JoinType::Inner, None, column)?
    } else if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        let projection = filter.projection().as_deref();
        (
            filter.input(),
            projection.map_or(column, |columns| columns[column]),
        )
    } else if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let column = projection.expr()[column].expr.downcast_ref::<Column>()?;
        (projection.input(), column.index())
    } else if let Some(decode) = plan.downcast_ref::<DecodeObjectIdsExec>() {
        (decode.input(), decode.retained_input_column(column)?)
    } else if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        let (key, _) = aggregate.group_expr().expr().get(column)?;
        (aggregate.input(), key.downcast_ref::<Column>()?.index())
    } else {
        let is_scan = plan.children().is_empty();
        return (is_scan && plan.schema().fields().len() == 1).then_some(plan);
    };
    find_key_scan(input, column)
}

/// The input of a join that has its output column `column`, and the index of the column there.
fn find_join_input<'a>(
    left: &'a Arc<dyn ExecutionPlan>,
    right: &'a Arc<dyn ExecutionPlan>,
    join_type: &JoinType,
    projection: Option<&[usize]>,
    column: usize,
) -> Option<(&'a Arc<dyn ExecutionPlan>, usize)> {
    let column = projection.map_or(column, |columns| columns[column]);
    let (_, columns) = build_join_schema(&left.schema(), &right.schema(), join_type);
    let ColumnIndex { index, side } = columns[column];
    match side {
        JoinSide::Left => Some((left, index)),
        JoinSide::Right => Some((right, index)),
        JoinSide::None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparql::optimizer::test_utils::{
        mem_exec, plan_str, single_partition_config,
    };
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::ColumnStatistics;
    use datafusion::common::stats::Precision;
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::physical_expr::expressions::lit;
    use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::filter::FilterExecBuilder;
    use datafusion::physical_plan::test::exec::StatisticsExec;
    use datafusion::physical_plan::union::UnionExec;
    use insta::assert_snapshot;

    /// A hash join of the outer rows with the subquery's rows, as DataFusion plans `FILTER EXISTS`
    /// (`LeftSemi`) and `FILTER NOT EXISTS` (`LeftAnti`).
    fn join(
        join_type: JoinType,
        outer_rows: i32,
        subquery_rows: i32,
    ) -> Arc<dyn ExecutionPlan> {
        let on = vec![(
            Arc::new(Column::new("outer", 0)) as _,
            Arc::new(Column::new("subquery", 0)) as _,
        )];
        HashJoinExecBuilder::new(
            mem_exec("outer", (0..outer_rows).collect()),
            mem_exec("subquery", (0..subquery_rows).collect()),
            on,
            join_type,
        )
        .with_partition_mode(PartitionMode::CollectLeft)
        .build_exec()
        .unwrap()
    }

    /// The optimized join's type and the input that its hash table is built on.
    fn optimize(plan: Arc<dyn ExecutionPlan>) -> (JoinType, String) {
        let optimized = ExistenceJoinSelection::new()
            .optimize(plan, &single_partition_config(false))
            .unwrap();
        let join = optimized.downcast_ref::<HashJoinExec>().unwrap();
        let build_side = join.left().schema().field(0).name().clone();
        (*join.join_type(), build_side)
    }

    #[test]
    fn builds_not_exists_on_a_smaller_subquery() {
        let optimized = optimize(join(JoinType::LeftAnti, 10, 2));
        assert_eq!(optimized, (JoinType::RightAnti, "subquery".to_owned()));
    }

    #[test]
    fn builds_exists_on_a_smaller_subquery() {
        let optimized = optimize(join(JoinType::LeftSemi, 10, 2));
        assert_eq!(optimized, (JoinType::RightSemi, "subquery".to_owned()));
    }

    #[test]
    fn keeps_building_on_a_smaller_outer_side() {
        let optimized = optimize(join(JoinType::LeftAnti, 2, 10));
        assert_eq!(optimized, (JoinType::LeftAnti, "outer".to_owned()));
    }

    #[test]
    fn leaves_inner_joins_to_the_bgp_planner() {
        let optimized = optimize(join(JoinType::Inner, 10, 2));
        assert_eq!(optimized, (JoinType::Inner, "outer".to_owned()));
    }

    /// A scan of a pattern that matches `rows` quads and binds `variables`, given with the number
    /// of their distinct values, if known.
    fn scan(rows: usize, variables: &[(&str, Option<usize>)]) -> Arc<dyn ExecutionPlan> {
        let fields = variables
            .iter()
            .map(|(name, _)| Field::new(*name, DataType::Int64, false))
            .collect::<Vec<_>>();
        let statistics = Statistics {
            num_rows: Precision::Inexact(rows),
            total_byte_size: Precision::Inexact(rows * fields.len() * size_of::<i64>()),
            column_statistics: variables
                .iter()
                .map(|(_, distinct)| ColumnStatistics {
                    distinct_count: distinct
                        .map_or(Precision::Absent, Precision::Inexact),
                    ..ColumnStatistics::new_unknown()
                })
                .collect(),
        };
        Arc::new(StatisticsExec::new(statistics, Schema::new(fields)))
    }

    /// Joins `left` and `right` on their variables `on`.
    fn hash_join(
        join_type: JoinType,
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: &[&str],
    ) -> HashJoinExecBuilder {
        let on = on
            .iter()
            .map(|on| {
                (
                    Arc::new(Column::new_with_schema(on, &left.schema()).unwrap()) as _,
                    Arc::new(Column::new_with_schema(on, &right.schema()).unwrap()) as _,
                )
            })
            .collect();
        HashJoinExecBuilder::new(left, right, on, join_type)
            .with_partition_mode(PartitionMode::CollectLeft)
    }

    /// The optimized plan of `outer FILTER NOT EXISTS { subquery }`, which share the variables `on`.
    fn optimize_not_exists(
        outer: Arc<dyn ExecutionPlan>,
        subquery: Arc<dyn ExecutionPlan>,
        on: &[&str],
    ) -> Arc<dyn ExecutionPlan> {
        let join = hash_join(JoinType::LeftAnti, outer, subquery, on);
        ExistenceJoinSelection::new()
            .optimize(join.build_exec().unwrap(), &single_partition_config(false))
            .unwrap()
    }

    /// The products of a type: 10 out of 100.
    fn products_of_type() -> Arc<dyn ExecutionPlan> {
        scan(10, &[("product", Some(10))])
    }

    /// The offers for `products`. Each of the 100 products has 10 offers.
    fn offers_for(products: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let offers = scan(1000, &[("offer", Some(1000)), ("product", Some(100))]);
        let product = products.schema().index_of("product").unwrap();
        let offer = products.schema().fields().len();
        hash_join(JoinType::Inner, products, offers, &["product"])
            .with_projection(Some(vec![offer, product]))
            .build_exec()
            .unwrap()
    }

    /// The features of the products. Each of the 100 products has 5 of the 50 features.
    fn features() -> Arc<dyn ExecutionPlan> {
        scan(500, &[("product", Some(100)), ("feature", Some(50))])
    }

    /// 10 products have 100 offers and 50 of the 500 features.
    #[test]
    fn builds_on_the_subquery_rows_that_the_outer_side_can_match() {
        let outer = offers_for(products_of_type());
        let optimized = optimize_not_exists(outer, features(), &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@0, product@1)]
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@0)]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(500)
          HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    /// Without distinct counts, all 500 features could belong to the 10 products.
    #[test]
    fn keeps_a_smaller_outer_side_if_the_matching_subquery_rows_are_unknown() {
        let outer = offers_for(products_of_type());
        let features = scan(500, &[("product", None), ("feature", None)]);
        let optimized = optimize_not_exists(outer, features, &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=LeftAnti, on=[(product@1, product@0)]
          HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(1000)
          StatisticsExec: col_count=2, row_count=Inexact(500)
        ");
    }

    /// The join builds on the smaller subquery anyway, so dropping rows from it can only help.
    #[test]
    fn narrows_a_smaller_subquery_without_distinct_counts() {
        let outer = offers_for(products_of_type());
        let features = scan(50, &[("product", None), ("feature", None)]);
        let optimized = optimize_not_exists(outer, features, &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@0, product@1)]
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@0)]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(50)
          HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    /// The outer side has 100 rows with two columns, and the subquery 300 rows with one. For the 10
    /// products, 110 rows have to be built.
    #[test]
    fn compares_the_matching_subquery_rows_by_their_size_in_bytes() {
        let offers = scan(10, &[("offer", None)]);
        let outer = Arc::new(CrossJoinExec::new(offers, products_of_type()));
        let reviewed = scan(300, &[("product", Some(30))]);
        let plan = plan_str(&optimize_not_exists(outer, reviewed, &["product"]));
        assert!(plan.contains("RightAnti"), "not swapped: {plan}");
        assert!(plan.contains("RightSemi"), "not narrowed: {plan}");
    }

    /// DataFusion builds a single hash table on up to 4 MiB, or on up to 131,072 rows if their size is
    /// unknown, as it is after the narrowing. The rows of the features have 16 bytes. With 14 distinct
    /// products, 142,857 of the 200,000 features remain.
    #[test]
    fn narrowing_does_not_change_the_partition_mode() {
        for (rows, products, mode) in [
            (200_000, None, "CollectLeft"),
            (200_000, Some(14), "CollectLeft"),
            (300_000, None, "Partitioned"),
        ] {
            let offers = scan(1_000_000, &[("offer", None)]);
            let outer = CrossJoinExec::new(offers, products_of_type());
            let features = scan(rows, &[("product", products), ("feature", None)]);
            let join =
                hash_join(JoinType::LeftAnti, Arc::new(outer), features, &["product"])
                    .with_partition_mode(PartitionMode::Auto);
            let optimized = ExistenceJoinSelection::new()
                .optimize(join.build_exec().unwrap(), &single_partition_config(false))
                .unwrap();
            let plan = plan_str(&optimized);
            let join = format!("HashJoinExec: mode={mode}, join_type=RightAnti");
            assert!(plan.starts_with(&join), "{rows} rows: {plan}");
            assert!(plan.contains("RightSemi"), "not narrowed: {plan}");
        }
    }

    /// 90 products have 450 of the 500 features.
    #[test]
    fn does_not_narrow_the_subquery_if_most_of_its_rows_remain() {
        let outer = offers_for(scan(90, &[("product", Some(90))]));
        let optimized = optimize_not_exists(outer, features(), &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@0, product@1)]
          StatisticsExec: col_count=2, row_count=Inexact(500)
          HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
            StatisticsExec: col_count=1, row_count=Inexact(90)
            StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    /// The outer side combines 40 of the 50 features with 10 of the 100 products.
    #[test]
    fn narrows_the_subquery_by_its_most_selective_key() {
        for on in [["feature", "product"], ["product", "feature"]] {
            let some_features = scan(40, &[("feature", Some(40))]);
            let outer = CrossJoinExec::new(some_features, products_of_type());
            let features = scan(2000, &[("feature", Some(50)), ("product", Some(100))]);
            let plan = plan_str(&optimize_not_exists(Arc::new(outer), features, &on));
            let narrowing = "RightSemi, on=[(product@0, product@1)]";
            assert!(plan.contains(narrowing), "{plan}");
        }
    }

    /// Filters and projections do not change which products the offers can have.
    #[test]
    fn narrows_the_subquery_by_a_pattern_below_filters_and_projections() {
        let filter = FilterExecBuilder::new(lit(true), offers_for(products_of_type()))
            .with_default_selectivity(100)
            .apply_projection(Some(vec![1, 0]))
            .unwrap()
            .build()
            .unwrap();
        let columns = ["offer", "product"].map(|name| {
            let column = Column::new_with_schema(name, &filter.schema()).unwrap();
            (Arc::new(column) as _, name.to_owned())
        });
        let outer = ProjectionExec::try_new(columns, Arc::new(filter)).unwrap();
        let optimized = optimize_not_exists(Arc::new(outer), features(), &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@0, product@1)]
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@0)]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(500)
          ProjectionExec: expr=[offer@1 as offer, product@0 as product]
            FilterExec: true, projection=[product@1, offer@0]
              HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
                StatisticsExec: col_count=1, row_count=Inexact(10)
                StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    /// Swapping the join of the first filter moves the outer side to its right input.
    #[test]
    fn narrows_the_subqueries_of_two_filters() {
        let on = &["product"];
        let outer = offers_for(products_of_type());
        let outer = hash_join(JoinType::LeftSemi, outer, features(), on);
        let reviews = scan(400, &[("review", Some(400)), ("product", Some(100))]);
        let optimized = optimize_not_exists(outer.build_exec().unwrap(), reviews, on);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@1, product@1)]
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@1)]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(400)
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@1)]
            HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@0)]
              StatisticsExec: col_count=1, row_count=Inexact(10)
              StatisticsExec: col_count=2, row_count=Inexact(500)
            HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
              StatisticsExec: col_count=1, row_count=Inexact(10)
              StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    #[test]
    fn does_not_narrow_the_subquery_by_a_pattern_with_two_variables() {
        let outer = offers_for(scan(10, &[("producer", Some(5)), ("product", Some(10))]));
        let features = scan(50, &[("product", Some(50)), ("feature", Some(50))]);
        let optimized = optimize_not_exists(outer, features, &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@0, product@1)]
          StatisticsExec: col_count=2, row_count=Inexact(50)
          HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@1, product@1)], projection=[offer@2, product@1]
            StatisticsExec: col_count=2, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    /// Neither pattern of a `UNION` binds all the products of the outer side.
    #[test]
    fn does_not_narrow_the_subquery_by_one_branch_of_a_union() {
        let products = vec![products_of_type(), products_of_type()];
        let outer = offers_for(UnionExec::try_new(products).unwrap());
        let features = scan(50, &[("product", Some(50)), ("feature", Some(50))]);
        let optimized = optimize_not_exists(outer, features, &["product"]);
        assert_snapshot!(plan_str(&optimized), @"
        HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(product@0, product@1)]
          StatisticsExec: col_count=2, row_count=Inexact(50)
          HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
            UnionExec
              StatisticsExec: col_count=1, row_count=Inexact(10)
              StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(1000)
        ");
    }

    /// Rows of the subquery with a NULL key matter to these joins, and the outer side's patterns do
    /// not tell whether there are any.
    #[test]
    fn does_not_narrow_the_subquery_if_null_keys_matter() {
        let join = || {
            let outer = offers_for(products_of_type());
            let features = scan(50, &[("product", Some(50)), ("feature", Some(50))]);
            hash_join(JoinType::LeftAnti, outer, features, &["product"])
        };
        for join in [
            join().with_null_aware(true),
            join().with_null_equality(NullEquality::NullEqualsNull),
        ] {
            let optimized = ExistenceJoinSelection::new()
                .optimize(join.build_exec().unwrap(), &single_partition_config(false))
                .unwrap();
            let plan = plan_str(&optimized);
            assert!(plan.contains("RightAnti"), "not swapped: {plan}");
            assert!(!plan.contains("RightSemi"), "narrowed: {plan}");
        }
    }

    /// An aggregate over all pairs of `features` and an offer for the products of a type, except the
    /// pairs that the features of the products list.
    #[test]
    fn narrows_the_pairs_that_an_aggregate_leaves_out() {
        let optimize = |features: usize| {
            let offers = offers_for(products_of_type());
            let product = Column::new_with_schema("product", &offers.schema()).unwrap();
            let product = (Arc::new(product) as _, "product".to_owned());
            let schema = offers.schema();
            let products = AggregateExec::try_new(
                AggregateMode::Partial,
                PhysicalGroupBy::new_single(vec![product]),
                vec![],
                vec![],
                offers,
                schema,
            );
            let features = scan(features, &[("feature", Some(features))]);
            let schema = features.schema();
            let plan = AggregateExceptExec::new(
                features,
                Arc::new(products.unwrap()),
                scan(500, &[("feature", Some(50)), ("product", Some(100))]),
                vec![0],
                vec![0],
                vec![],
                schema,
            );
            ExistenceJoinSelection::new()
                .optimize(Arc::new(plan), &single_partition_config(false))
                .unwrap()
        };
        // The 10 products have 50 of the 500 features.
        assert_snapshot!(plan_str(&optimize(50)), @"
        AggregateExceptExec: gby=[feature@0], aggr=[], keys=[feature@0]
          StatisticsExec: col_count=1, row_count=Inexact(50)
          AggregateExec: mode=Partial, gby=[product@1 as product], aggr=[]
            HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
              StatisticsExec: col_count=1, row_count=Inexact(10)
              StatisticsExec: col_count=2, row_count=Inexact(1000)
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, product@1)]
            StatisticsExec: col_count=1, row_count=Inexact(10)
            StatisticsExec: col_count=2, row_count=Inexact(500)
        ");
        // The 2 features belong to 20 products.
        assert_snapshot!(plan_str(&optimize(2)), @"
        AggregateExceptExec: gby=[feature@0], aggr=[], keys=[feature@0]
          StatisticsExec: col_count=1, row_count=Inexact(2)
          AggregateExec: mode=Partial, gby=[product@1 as product], aggr=[]
            HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[offer@1, product@0]
              StatisticsExec: col_count=1, row_count=Inexact(10)
              StatisticsExec: col_count=2, row_count=Inexact(1000)
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(feature@0, feature@0)]
            StatisticsExec: col_count=1, row_count=Inexact(2)
            StatisticsExec: col_count=2, row_count=Inexact(500)
        ");
    }

    /// A scan holds the state of its execution, such as the dynamic filters of the joins above it.
    #[test]
    fn narrows_the_subquery_by_a_scan_of_its_own() {
        let outer: Arc<dyn ExecutionPlan> = Arc::new(CrossJoinExec::new(
            mem_exec("offer", (0..100).collect()),
            mem_exec("product", (0..10).collect()),
        ));
        let subquery = mem_exec("product", (0..200).collect());
        let optimized = optimize_not_exists(outer, subquery, &["product"]);

        let mut scans = Vec::new();
        optimized
            .apply(|plan| {
                if plan.children().is_empty() {
                    scans.push(Arc::clone(plan));
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        let [narrowing, _, _, products] = scans.as_slice() else {
            panic!("the subquery is not narrowed: {}", plan_str(&optimized));
        };
        assert_eq!(plan_str(narrowing), plan_str(products));
        assert!(!Arc::ptr_eq(narrowing, products));
    }
}
