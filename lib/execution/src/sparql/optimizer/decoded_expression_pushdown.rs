use datafusion::common::HashSet;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::collect_columns;
use datafusion::physical_expr::{PhysicalExpr, conjunction, split_conjunction};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateInputMode};
use datafusion::physical_plan::filter::{FilterExec, FilterExecBuilder};
use rdf_fusion_common::DFResult;
use rdf_fusion_physical::object_id::exec::DecodeObjectIdsExec;
use std::iter::zip;
use std::sync::Arc;

/// Moves the conditions of filters and the arguments of aggregates into the [`DecodeObjectIdsExec`]
/// below them, which evaluates an expression only once per distinct object id if the ids repeat.
///
/// An expression can move if it needs a single decoded column that nothing else needs. For example,
/// `FILTER(?price < 5)` can move if `?price` is neither part of the filter's output nor of another
/// condition such as `?price < ?limit`.
#[derive(Debug, Default)]
pub struct DecodedExpressionPushdown;

impl DecodedExpressionPushdown {
    /// Creates a new [`DecodedExpressionPushdown`] rule.
    pub fn new() -> Self {
        Self
    }
}

impl PhysicalOptimizerRule for DecodedExpressionPushdown {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|plan| {
            let optimized = if let Some(filter) = plan.downcast_ref::<FilterExec>() {
                push_down_conditions(filter)?
            } else if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
                push_down_arguments(aggregate)?
            } else {
                None
            };
            Ok(optimized.map_or_else(|| Transformed::no(plan), Transformed::yes))
        })
        .data()
    }

    fn name(&self) -> &str {
        "DecodedExpressionPushdown"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn push_down_conditions(filter: &FilterExec) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
    let Some(decode) = filter.input().downcast_ref::<DecodeObjectIdsExec>() else {
        return Ok(None);
    };
    // Without a projection, the output contains all columns.
    let Some(output) = filter.projection() else {
        return Ok(None);
    };

    let mut conditions = Vec::<Arc<dyn PhysicalExpr>>::new();
    for condition in split_conjunction(filter.predicate()) {
        let columns = collect_columns(condition);
        let same_column = conditions
            .iter_mut()
            .find(|other| columns.len() == 1 && collect_columns(other) == columns);
        match same_column {
            Some(other) => {
                *other = conjunction([Arc::clone(other), Arc::clone(condition)]);
            }
            None => conditions.push(Arc::clone(condition)),
        }
    }

    let output = output.iter().copied().collect();
    let Some(decode) = push_down(decode, &mut conditions, &output)? else {
        return Ok(None);
    };
    let filter = FilterExecBuilder::from(filter)
        .with_predicate(conjunction(conditions))
        .with_input(Arc::new(decode))
        .build()?;
    Ok(Some(Arc::new(filter)))
}

fn push_down_arguments(
    aggregation: &AggregateExec,
) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
    let Some(decode) = aggregation.input().downcast_ref::<DecodeObjectIdsExec>() else {
        return Ok(None);
    };
    let aggregates = aggregation.aggr_expr();
    if aggregation.mode().input_mode() != AggregateInputMode::Raw {
        return Ok(None);
    }

    let groups = aggregation.group_expr().input_exprs();
    let filters = aggregation.filter_expr();
    let needed = groups
        .iter()
        .chain(filters.iter().flatten())
        .flat_map(collect_columns)
        .map(|column| column.index())
        .collect();
    let mut arguments = aggregates.iter().flat_map(|a| a.expressions()).collect();
    let Some(decode) = push_down(decode, &mut arguments, &needed)? else {
        return Ok(None);
    };

    let mut arguments = arguments.into_iter();
    let aggregates = aggregates.iter().map(|aggregate| {
        let count = aggregate.expressions().len();
        let arguments = arguments.by_ref().take(count).collect();
        aggregate
            .with_new_expressions(arguments, vec![])
            .map(Arc::new)
    });
    let Some(aggregates) = aggregates.collect() else {
        // The rows of an aggregate have an order.
        return Ok(None);
    };
    let decode_schema = decode.schema();
    let aggregation = AggregateExec::try_new(
        *aggregation.mode(),
        aggregation.group_expr().clone(),
        aggregates,
        filters.to_vec(),
        Arc::new(decode),
        decode_schema,
    )?;
    Ok(Some(Arc::new(aggregation)))
}

/// Moves those of the `exprs` into `decode` that alone need a decoded column, and replaces them with
/// their result. The `needed` columns must remain decoded.
///
/// Returns `None` if there is nothing to move.
fn push_down(
    decode: &DecodeObjectIdsExec,
    exprs: &mut Vec<Arc<dyn PhysicalExpr>>,
    needed: &HashSet<usize>,
) -> DFResult<Option<DecodeObjectIdsExec>> {
    let columns = exprs.iter().map(collect_columns).collect::<Vec<_>>();
    let mut moved = Vec::new();
    for index in 0..decode.schema().fields().len() {
        let mut users = zip(&*exprs, &columns)
            .filter(|(_, columns)| columns.iter().any(|column| column.index() == index));
        if let Some((expr, columns)) = users.next()
            && decode.is_decoded(index)
            && !needed.contains(&index)
            && users.all(|(user, _)| user.as_ref() == expr.as_ref())
            && columns.len() == 1
            && !expr.is::<Column>()
            && !is_volatile(expr)
        {
            moved.push((index, Arc::clone(expr)));
        }
    }
    if moved.is_empty() {
        return Ok(None);
    }

    let decode = decode.with_evaluated_columns(&moved)?;
    for (index, moved) in moved {
        let result = Column::new(decode.schema().field(index).name(), index);
        let result = Arc::new(result) as Arc<dyn PhysicalExpr>;
        for expr in exprs.iter_mut().filter(|e| e.as_ref() == moved.as_ref()) {
            *expr = Arc::clone(&result);
        }
    }
    Ok(Some(decode))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparql::optimizer::test_utils::plan_str;
    use datafusion::arrow::compute::SortOptions;
    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::functions::math::random;
    use datafusion::functions::string::upper;
    use datafusion::functions_aggregate::first_last::first_value_udaf;
    use datafusion::functions_aggregate::min_max::min_udaf;
    use datafusion::logical_expr::{
        AggregateUDF, ColumnarValue, Operator, ScalarUDF, Volatility, create_udf,
    };
    use datafusion::physical_expr::aggregate::AggregateExprBuilder;
    use datafusion::physical_expr::expressions::{binary, cast, col, lit};
    use datafusion::physical_expr::{PhysicalSortExpr, ScalarFunctionExpr};
    use datafusion::physical_plan::aggregates::{AggregateMode, PhysicalGroupBy};
    use datafusion::physical_plan::empty::EmptyExec;
    use rdf_fusion_physical::object_id::exec::ObjectIdDecodingExecProjection;

    /// Decodes the ids `a` and `b`, and retains the id `c`.
    fn decode() -> Arc<dyn ExecutionPlan> {
        let ids = ["a", "b", "c"].map(|name| Field::new(name, DataType::Int64, true));
        let ids = Arc::new(EmptyExec::new(Arc::new(Schema::new(ids.to_vec()))));
        let udf = create_udf(
            "decode",
            vec![DataType::Int64],
            DataType::Utf8,
            Volatility::Immutable,
            Arc::new(|ids: &[ColumnarValue]| ids[0].cast_to(&DataType::Utf8, None)),
        );
        let decoded = ["a", "b"].map(|name| ObjectIdDecodingExecProjection::Decode {
            source_column: name.to_owned(),
            target_column: name.to_owned(),
        });
        let retained = ObjectIdDecodingExecProjection::Column {
            source_column: "c".to_owned(),
            target_column: "c".to_owned(),
        };
        let projections = decoded.into_iter().chain([retained]).collect();
        Arc::new(DecodeObjectIdsExec::try_new(ids, projections, Arc::new(udf)).unwrap())
    }

    fn column(name: &str) -> Arc<dyn PhysicalExpr> {
        col(name, &decode().schema()).unwrap()
    }

    fn compare(
        left: Arc<dyn PhysicalExpr>,
        op: Operator,
        right: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        binary(left, op, right, &decode().schema()).unwrap()
    }

    fn call(
        function: Arc<ScalarUDF>,
        args: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Arc<dyn PhysicalExpr> {
        let schema = decode().schema();
        let call = ScalarFunctionExpr::try_new(function, args, &schema, Arc::default());
        Arc::new(call.unwrap())
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        DecodedExpressionPushdown
            .optimize(plan, &ConfigOptions::default())
            .unwrap()
    }

    /// Optimizes a filter with an optional projection.
    fn optimize_filter<const N: usize>(
        conditions: [Arc<dyn PhysicalExpr>; N],
        projection: Option<&[usize]>,
    ) -> String {
        let filter = FilterExecBuilder::new(conjunction(conditions), decode())
            .apply_projection(projection.map(<[usize]>::to_vec))
            .unwrap()
            .build()
            .unwrap();
        plan_str(&optimize(Arc::new(filter)))
    }

    #[test]
    fn evaluates_all_conditions_on_a_column_at_once() {
        let conditions = [
            compare(column("a"), Operator::Gt, lit("1")),
            compare(column("b"), Operator::Eq, lit("2")),
            compare(column("a"), Operator::Lt, lit("3")),
            compare(column("c"), Operator::NotEq, lit(4_i64)),
        ];
        insta::assert_snapshot!(optimize_filter(conditions, Some(&[2])), @r"
        FilterExec: a > 1 AND a < 3@0 AND b = 2@1 AND c@2 != 4, projection=[c@2]
          DecodeObjectIdsExec: projections=[decode(a) > 1 AND decode(a) < 3, decode(b) = 2, c]
            EmptyExec
        ");
    }

    #[test]
    fn decodes_columns_that_the_output_or_another_condition_needs() {
        let a = compare(column("a"), Operator::Gt, lit("1"));
        let b = compare(column("b"), Operator::Gt, lit("2"));
        insta::assert_snapshot!(optimize_filter([Arc::clone(&a), Arc::clone(&b)], Some(&[1, 2])), @r"
        FilterExec: a > 1@0 AND b@1 > 2, projection=[b@1, c@2]
          DecodeObjectIdsExec: projections=[decode(a) > 1, decode(b) as b, c]
            EmptyExec
        ");

        insta::assert_snapshot!(optimize_filter([Arc::clone(&a), Arc::clone(&b)], None), @r"
        FilterExec: a@0 > 1 AND b@1 > 2
          DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
            EmptyExec
        ");

        let ab = compare(column("a"), Operator::Eq, column("b"));
        insta::assert_snapshot!(optimize_filter([a, b, Arc::clone(&ab)], Some(&[2])), @r"
        FilterExec: a@0 > 1 AND b@1 > 2 AND a@0 = b@1, projection=[c@2]
          DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
            EmptyExec
        ");
        insta::assert_snapshot!(optimize_filter([ab], Some(&[2])), @r"
        FilterExec: a@0 = b@1, projection=[c@2]
          DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
            EmptyExec
        ");
    }

    #[test]
    fn evaluates_volatile_conditions_for_each_row() {
        let schema = decode().schema();
        let number = cast(column("a"), &schema, DataType::Float64).unwrap();
        let random = compare(number, Operator::Lt, call(random(), vec![]));
        insta::assert_snapshot!(optimize_filter([random], Some(&[2])), @r"
        FilterExec: CAST(a@0 AS Float64) < random(), projection=[c@2]
          DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
            EmptyExec
        ");
    }

    struct Aggregate {
        function: Arc<AggregateUDF>,
        argument: Arc<dyn PhysicalExpr>,
        order_by: Option<Arc<dyn PhysicalExpr>>,
        filter: Option<Arc<dyn PhysicalExpr>>,
    }

    /// `MIN(UPPER(name))`
    fn min_upper(name: &str) -> Aggregate {
        Aggregate {
            function: min_udaf(),
            argument: call(upper(), vec![column(name)]),
            order_by: None,
            filter: None,
        }
    }

    /// Returns the arguments of the optimized aggregates and the plan of their input.
    fn optimize_aggregates<const N: usize>(
        mode: AggregateMode,
        group_by: &str,
        aggregates: [Aggregate; N],
    ) -> String {
        let schema = decode().schema();
        let filters = aggregates.iter().map(|a| a.filter.clone()).collect();
        let build = |aggregate: Aggregate| {
            let order_by = aggregate
                .order_by
                .map(|expr| PhysicalSortExpr::new(expr, SortOptions::default()));
            AggregateExprBuilder::new(aggregate.function, vec![aggregate.argument])
                .schema(SchemaRef::clone(&schema))
                .alias("aggregate")
                .order_by(order_by.into_iter().collect())
                .build()
                .map(Arc::new)
                .unwrap()
        };
        let group_by = vec![(column(group_by), group_by.to_owned())];
        let aggregates = AggregateExec::try_new(
            mode,
            PhysicalGroupBy::new_single(group_by),
            aggregates.map(build).to_vec(),
            filters,
            decode(),
            SchemaRef::clone(&schema),
        );

        let optimized = optimize(Arc::new(aggregates.unwrap()));
        let aggregates = optimized.downcast_ref::<AggregateExec>().unwrap();
        let arguments = aggregates.aggr_expr().iter().flat_map(|a| a.expressions());
        let arguments = arguments.map(|argument| argument.to_string());
        let arguments = arguments.collect::<Vec<_>>().join(", ");
        format!("{arguments}\n{}", plan_str(aggregates.input()))
    }

    #[test]
    fn evaluates_the_arguments_of_aggregates() {
        let aggregates = [min_upper("a"), min_upper("b"), min_upper("a")];
        insta::assert_snapshot!(optimize_aggregates(AggregateMode::Partial, "c", aggregates), @r"
        upper(a)@0, upper(b)@1, upper(a)@0
        DecodeObjectIdsExec: projections=[upper(decode(a)), upper(decode(b)), c]
          EmptyExec
        ");
    }

    #[test]
    fn decodes_columns_that_an_aggregation_needs_more_than_once() {
        // The argument of another aggregate
        let min = |name| Aggregate {
            argument: column(name),
            ..min_upper(name)
        };
        let aggregates = [min_upper("a"), min("a"), min("b")];
        insta::assert_snapshot!(optimize_aggregates(AggregateMode::Single, "c", aggregates), @r"
        upper(a@0), a@0, b@1
        DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
          EmptyExec
        ");

        // The groups
        let aggregates = [min_upper("a"), min_upper("b")];
        insta::assert_snapshot!(optimize_aggregates(AggregateMode::Single, "b", aggregates), @r"
        upper(a)@0, upper(b@1)
        DecodeObjectIdsExec: projections=[upper(decode(a)), decode(b) as b, c]
          EmptyExec
        ");

        // The order of the rows and the filter
        let first = Aggregate {
            function: first_value_udaf(),
            order_by: Some(column("a")),
            ..min_upper("a")
        };
        let filtered = Aggregate {
            filter: Some(compare(column("b"), Operator::Gt, lit("1"))),
            ..min_upper("b")
        };
        insta::assert_snapshot!(optimize_aggregates(AggregateMode::Single, "c", [first, filtered]), @r"
        upper(a@0), upper(b@1)
        DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
          EmptyExec
        ");
    }

    #[test]
    fn leaves_aggregations_of_intermediate_results_alone() {
        let aggregates = [min_upper("a")];
        insta::assert_snapshot!(optimize_aggregates(AggregateMode::Final, "c", aggregates), @r"
        upper(a@0)
        DecodeObjectIdsExec: projections=[decode(a) as a, decode(b) as b, c]
          EmptyExec
        ");
    }
}
