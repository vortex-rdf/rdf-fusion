use datafusion::common::{Column, DFSchemaRef, plan_err};
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};
use itertools::Itertools;
use rdf_fusion_common::DFResult;
use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

/// Aggregates, for each group, all rows except those that are listed for the group.
///
/// The result is the same as that of the following plan, which goes through all pairs of a group
/// and a row. [`AggregateExceptRule`](super::AggregateExceptRule) replaces such plans.
///
/// ```text
/// Aggregate: groupBy=[[group_by]], aggr=[[aggregates]]
///   LeftAnti Join: group_keys, row_keys
///     Cross Join:
///       groups
///       rows
///     excluded
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct AggregateExceptNode {
    /// The groups. If a group has several rows, each of them counts.
    pub groups: LogicalPlan,
    /// The rows to aggregate.
    pub rows: LogicalPlan,
    /// The pairs of a group and a row that do not belong together.
    pub excluded: LogicalPlan,
    /// The columns of `groups` that identify a group.
    pub group_by: Vec<Column>,
    /// The columns of `groups` and `excluded` that must be equal.
    pub group_keys: Vec<(Column, Column)>,
    /// The columns of `rows` and `excluded` that must be equal.
    pub row_keys: Vec<(Column, Column)>,
    /// The aggregates of columns of `rows`.
    pub aggregates: Vec<Expr>,
    /// The `group_by` columns, followed by the results of the `aggregates`.
    pub schema: DFSchemaRef,
}

impl fmt::Debug for AggregateExceptNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        UserDefinedLogicalNodeCore::fmt_for_explain(self, f)
    }
}

impl PartialOrd for AggregateExceptNode {
    fn partial_cmp(&self, _other: &Self) -> Option<Ordering> {
        None
    }
}

impl UserDefinedLogicalNodeCore for AggregateExceptNode {
    fn name(&self) -> &str {
        "AggregateExcept"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.groups, &self.rows, &self.excluded]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        self.aggregates.clone()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys = self.group_keys.iter().chain(&self.row_keys);
        write!(
            f,
            "AggregateExcept: groupBy=[[{}]], aggr=[[{}]], except=[[{}]]",
            self.group_by.iter().format(", "),
            self.aggregates.iter().format(", "),
            keys.format_with(", ", |(key, excluded), f| {
                f(&format_args!("{key} = {excluded}"))
            }),
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> DFResult<Self> {
        let Ok([groups, rows, excluded]) = <[_; 3]>::try_from(inputs) else {
            return plan_err!("AggregateExcept takes three inputs");
        };
        if exprs.len() != self.aggregates.len() {
            return plan_err!("AggregateExcept takes one expression per aggregate");
        }
        Ok(Self {
            groups,
            rows,
            excluded,
            group_by: self.group_by.clone(),
            group_keys: self.group_keys.clone(),
            row_keys: self.row_keys.clone(),
            aggregates: exprs,
            schema: Arc::clone(&self.schema),
        })
    }
}
