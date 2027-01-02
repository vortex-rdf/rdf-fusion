use super::AggregateExceptExec;
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::{Column, DFSchema, plan_err};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{LogicalPlan, UserDefinedLogicalNode};
use datafusion::physical_expr::aggregate::LoweredAggregateBuilder;
use datafusion::physical_expr::expressions::Column as PhysicalColumn;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, PhysicalGroupBy,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};
use rdf_fusion_common::DFResult;
use rdf_fusion_logical::aggregate_except::AggregateExceptNode;
use std::sync::Arc;

/// Plans an [`AggregateExceptNode`] as an [`AggregateExceptExec`].
///
/// The rows are aggregated per key below the [`AggregateExceptExec`], in parallel.
#[derive(Debug, Default)]
pub struct AggregateExceptPlanner;

#[async_trait]
impl ExtensionPlanner for AggregateExceptPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(node) = node.as_any().downcast_ref::<AggregateExceptNode>() else {
            return Ok(None);
        };
        let [groups, rows, excluded] = physical_inputs else {
            return plan_err!("AggregateExcept takes three inputs");
        };

        let rows_schema = rows.schema();
        let aggregates = node
            .aggregates
            .iter()
            .map(|aggregate| {
                let aggregate = LoweredAggregateBuilder::new(
                    aggregate,
                    node.rows.schema(),
                    &rows_schema,
                    session.execution_props(),
                    planning_ctx,
                );
                Ok(aggregate.build()?.aggregate)
            })
            .collect::<DFResult<Vec<_>>>()?;
        let keys = node.row_keys.iter().map(|(key, _)| key);
        let keys = projection(node.rows.schema(), keys)?
            .into_iter()
            .map(|key| (key.expr, key.alias))
            .collect();
        let states = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(keys),
            aggregates.clone(),
            vec![None; aggregates.len()],
            Arc::clone(rows),
            rows_schema,
        )?;

        let keys = node.group_keys.iter().chain(&node.row_keys);
        let keys =
            projection(node.excluded.schema(), keys.map(|(_, excluded)| excluded))?;
        let excluded = ProjectionExec::try_new(keys, Arc::clone(excluded))?;

        let group_columns = node.groups.schema();
        let group_by = node.group_by.iter();
        let group_keys = node.group_keys.iter().map(|(key, _)| key);
        Ok(Some(Arc::new(AggregateExceptExec::new(
            Arc::clone(groups),
            Arc::new(states),
            Arc::new(excluded),
            group_by
                .map(|column| group_columns.index_of_column(column))
                .collect::<DFResult<_>>()?,
            group_keys
                .map(|column| group_columns.index_of_column(column))
                .collect::<DFResult<_>>()?,
            aggregates,
            Arc::clone(node.schema.inner()),
        ))))
    }
}

/// The physical expressions of `columns`.
fn projection<'a>(
    schema: &DFSchema,
    columns: impl Iterator<Item = &'a Column>,
) -> DFResult<Vec<ProjectionExpr>> {
    columns
        .map(|column| {
            let index = schema.index_of_column(column)?;
            Ok(ProjectionExpr {
                expr: Arc::new(PhysicalColumn::new(&column.name, index)),
                alias: column.name.clone(),
            })
        })
        .collect()
}
