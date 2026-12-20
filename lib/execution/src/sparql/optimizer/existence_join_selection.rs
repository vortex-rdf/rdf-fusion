use datafusion::common::JoinType;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::physical_optimizer::join_selection::JoinSelection;
use datafusion::physical_optimizer::optimizer::ConfigOnlyContext;
use datafusion::physical_optimizer::{PhysicalOptimizerContext, PhysicalOptimizerRule};
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::{ExecutionPlan, StatisticsArgs};
use rdf_fusion_common::DFResult;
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
            plan.transform_up(|plan| build_on_smaller_input(plan, context))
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

/// Swaps a `LeftSemi` or `LeftAnti` hash join whose left input is the larger one.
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
    if !swappable
        || !join.dynamic_expressions_produced().is_empty()
        || !is_larger(join.left(), join.right(), context)?
    {
        return Ok(Transformed::no(plan));
    }
    Ok(Transformed::yes(join.swap_inputs(*join.partition_mode())?))
}

/// Compares two inputs as [`JoinSelection`] does: by their sizes in bytes if both are known,
/// otherwise by their row counts. Unknown statistics never swap a join.
fn is_larger(
    left: &Arc<dyn ExecutionPlan>,
    right: &Arc<dyn ExecutionPlan>,
    context: &dyn PhysicalOptimizerContext,
) -> DFResult<bool> {
    let args = StatisticsArgs::new();
    let left = context.compute_statistics(left, &args)?;
    let right = context.compute_statistics(right, &args)?;
    Ok(
        match (
            left.total_byte_size.get_value(),
            right.total_byte_size.get_value(),
        ) {
            (Some(left), Some(right)) => left > right,
            _ => match (left.num_rows.get_value(), right.num_rows.get_value()) {
                (Some(left), Some(right)) => left > right,
                _ => false,
            },
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparql::optimizer::test_utils::{mem_exec, single_partition_config};
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::joins::{HashJoinExecBuilder, PartitionMode};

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
}
