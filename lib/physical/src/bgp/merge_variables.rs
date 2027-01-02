use super::conditions::equal_variables;
use super::narrow_scans::{object_variable, quad_pattern};
use super::planner::{BgpPlanner, project};
use datafusion::catalog::Session;
use datafusion::common::stats::Precision;
use datafusion::common::{Column, DataFusionError, Result as DFResult};
use datafusion::logical_expr::expr_rewriter::replace_col;
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{Expr, Extension, LogicalPlan};
use datafusion::physical_expr::expressions::Column as PhysicalColumn;
use datafusion::physical_plan::{ExecutionPlan, StatisticsArgs, StatisticsContext};
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};
use futures::future::try_join_all;
use rdf_fusion_common::{NamedNodePattern, TermPattern, Variable};
use rdf_fusion_extensions::storage::ObjectCondition;
use rdf_fusion_logical::bgp::BgpNode;
use rdf_fusion_logical::quad_pattern::QuadPatternNode;
use std::collections::HashMap;
use std::sync::Arc;

impl BgpPlanner {
    /// Plans `bgp` with one variable instead of two if a filter requires them to be the same term,
    /// as `FILTER(?feature = ?other)` does in
    /// `ex:product1 ex:feature ?feature . ?product ex:feature ?other`. Their patterns are then
    /// joined on the variable, instead of evaluating the filter for every pair of their quads.
    ///
    /// Two literals can be equal without being the same term, such as `1` and `01`. So at least
    /// one of the variables must never be a literal. Returns `None` if there is no such filter.
    pub(super) async fn plan_with_merged_variables(
        &self,
        planner: &dyn PhysicalPlanner,
        bgp: &BgpNode,
        scans: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let patterns = bgp.patterns.iter().map(quad_pattern);
        let Some(patterns) = patterns.collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let mut filters: Vec<_> =
            bgp.filters.iter().flat_map(split_conjunction).collect();
        let mut equality = None;
        for (idx, filter) in filters.iter().enumerate() {
            let Some((variable, replaced)) = equal_variables(filter) else {
                continue;
            };
            if self.is_never_literal(variable, &patterns, scans).await?
                || self.is_never_literal(replaced, &patterns, scans).await?
            {
                equality = Some((idx, variable, replaced));
                break;
            }
        }
        let Some((idx, variable, replaced)) = equality else {
            return Ok(None);
        };
        filters.remove(idx);

        let merged = replace_variable(bgp, &patterns, &filters, replaced, variable)?;
        let scans = merged.patterns.iter().zip(patterns).zip(scans);
        let scans = try_join_all(scans.map(|((merged, pattern), scan)| async move {
            match quad_pattern(merged) {
                Some(merged) if merged != pattern => {
                    self.plan_quad_pattern(planner, merged, session, planning_ctx)
                        .await
                }
                _ => Ok(Arc::clone(scan)),
            }
        }))
        .await?;
        let inputs = merged.patterns.iter().collect::<Vec<_>>();
        let plan = self
            .plan_extension(planner, &merged, &inputs, &scans, session, planning_ctx)
            .await?
            .expect("a basic graph pattern is planned");

        // Both variables have the values of the one that is left.
        let schema = plan.schema();
        let projection = bgp.schema.fields().iter().map(|field| {
            let source = if field.name() == replaced {
                variable
            } else {
                field.name()
            };
            let column = PhysicalColumn::new_with_schema(source, &schema)?;
            Ok((Arc::new(column) as _, field.name().clone()))
        });
        let projection = projection.collect::<DFResult<Vec<_>>>()?;
        project(plan, projection).map(Some)
    }

    /// Returns whether `variable` is an IRI or a blank node in every solution of the `patterns`, as
    /// it is the subject, predicate or graph of one of them, or as the storage has no literal for
    /// it among the objects of one of them.
    async fn is_never_literal(
        &self,
        variable: &str,
        patterns: &[&QuadPatternNode],
        scans: &[Arc<dyn ExecutionPlan>],
    ) -> DFResult<bool> {
        if patterns
            .iter()
            .any(|pattern| names_resource(pattern, variable))
        {
            return Ok(true);
        }
        let Some(storage) = &self.storage else {
            return Ok(false);
        };
        for (pattern, scan) in patterns.iter().zip(scans) {
            if object_variable(pattern) != Some(variable) {
                continue;
            }
            let literals = storage
                .narrow_scan(scan, &[ObjectCondition::IsLiteral])
                .await?;
            if let Some(literals) = literals {
                let statistics = StatisticsContext::new()
                    .compute(literals.as_ref(), &StatisticsArgs::new())?;
                if statistics.num_rows == Precision::Exact(0) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

/// Returns whether `variable` is the subject, predicate or graph of `pattern`.
fn names_resource(pattern: &QuadPatternNode, variable: &str) -> bool {
    let pattern = pattern.quad_pattern();
    let triple = &pattern.triple_pattern;
    let subject = match &triple.subject {
        TermPattern::Variable(subject) => Some(subject),
        _ => None,
    };
    let predicate = match &triple.predicate {
        NamedNodePattern::Variable(predicate) => Some(predicate),
        NamedNodePattern::NamedNode(_) => None,
    };
    [subject, predicate, pattern.graph_variable.as_ref()]
        .into_iter()
        .flatten()
        .any(|resource| resource.as_str() == variable)
}

/// `bgp`, whose inputs are the `patterns`, with `filters` and with `variable` in place of the
/// variable `replaced`.
fn replace_variable(
    bgp: &BgpNode,
    patterns: &[&QuadPatternNode],
    filters: &[&Expr],
    replaced: &str,
    variable: &str,
) -> DFResult<BgpNode> {
    let new_variable = Variable::new_unchecked(variable);
    let patterns = patterns.iter().zip(&bgp.patterns).map(|(pattern, plan)| {
        let replacement = pattern.replace_variable(replaced, &new_variable)?;
        Ok(replacement.map_or_else(
            || plan.clone(),
            |pattern| {
                LogicalPlan::Extension(Extension {
                    node: Arc::new(pattern),
                })
            },
        ))
    });
    let (from, to) = (Column::from_name(replaced), Column::from_name(variable));
    let columns = HashMap::from([(&from, &to)]);
    let filters = filters
        .iter()
        .map(|filter| replace_col((*filter).clone(), &columns));
    let replace_all = |columns: &[Column]| {
        let mut replaced = Vec::with_capacity(columns.len());
        for column in columns {
            let column = if *column == from { &to } else { column };
            if !replaced.contains(column) {
                replaced.push(column.clone());
            }
        }
        replaced
    };
    Ok(BgpNode::try_new(
        patterns.collect::<DFResult<Vec<_>>>()?,
        filters.collect::<Result<Vec<_>, DataFusionError>>()?,
        bgp.projection.as_deref().map(replace_all),
        replace_all(&bgp.columns_to_decode),
    )?)
}
