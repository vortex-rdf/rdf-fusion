use super::AggregateExceptNode;
use crate::encoding::object_id::DecodeObjectIdsNode;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, ExprSchema, JoinType, NullEquality};
use datafusion::logical_expr::{
    Aggregate, Expr, Extension, Join, LogicalPlan, LogicalPlanBuilder,
    UserDefinedLogicalNode,
};
use datafusion::optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule};
use itertools::Itertools;
use rdf_fusion_common::DFResult;
use std::sync::Arc;

/// Replaces an aggregate over all pairs of a group and a row, except those that a subquery lists,
/// with an [`AggregateExceptNode`].
///
/// Such a plan comes from a `FILTER NOT EXISTS` over two patterns without a common variable, if one
/// of them has the variables of the `GROUP BY` and the other one those of the aggregates.
#[derive(Debug)]
pub struct AggregateExceptRule;

impl OptimizerRule for AggregateExceptRule {
    fn name(&self) -> &str {
        "AggregateExceptRule"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DFResult<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(aggregate) = &plan else {
            return Ok(Transformed::no(plan));
        };
        Ok(match replace(aggregate)? {
            Some(node) => Transformed::yes(extension(node)),
            None => Transformed::no(plan),
        })
    }
}

fn replace(aggregate: &Aggregate) -> DFResult<Option<AggregateExceptNode>> {
    let Some((anti_join, pairs)) = find_joins(&aggregate.input) else {
        return Ok(None);
    };
    let group_by = aggregate.group_expr.iter();
    let group_by = group_by.map(|expr| expr.try_as_col().cloned());
    let Some(group_by) = group_by.collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    // Without groups, there is a result even if no row remains.
    if group_by.is_empty() || !aggregate.aggr_expr.iter().all(is_mergeable) {
        return Ok(None);
    }
    let arguments = columns_of(&aggregate.aggr_expr);
    for (groups, rows) in [(&pairs.left, &pairs.right), (&pairs.right, &pairs.left)] {
        let Some((group_keys, row_keys)) = split_keys(anti_join, groups, rows) else {
            continue;
        };
        let groups = compute_on(groups, &aggregate.input, &group_by, group_keys)?;
        let rows = compute_on(rows, &aggregate.input, &arguments, row_keys)?;
        if let (Some((groups, group_keys)), Some((rows, row_keys))) = (groups, rows) {
            return Ok(Some(AggregateExceptNode {
                groups,
                rows,
                excluded: anti_join.right.as_ref().clone(),
                group_by,
                group_keys,
                row_keys,
                aggregates: aggregate.aggr_expr.clone(),
                schema: Arc::clone(&aggregate.schema),
            }));
        }
    }
    Ok(None)
}

fn extension(node: impl UserDefinedLogicalNode + 'static) -> LogicalPlan {
    LogicalPlan::Extension(Extension {
        node: Arc::new(node),
    })
}

/// Finds the anti join below `plan`, and the cross join that is its left input.
fn find_joins(plan: &LogicalPlan) -> Option<(&Join, &Join)> {
    let anti_join = match plan {
        LogicalPlan::Projection(projection) => return find_joins(&projection.input),
        LogicalPlan::Extension(Extension { node }) => {
            let decode = node.as_any().downcast_ref::<DecodeObjectIdsNode>()?;
            return find_joins(decode.input());
        }
        LogicalPlan::Join(join) => join,
        _ => return None,
    };
    let LogicalPlan::Join(pairs) = anti_join.left.as_ref() else {
        return None;
    };
    let is_supported = anti_join.join_type == JoinType::LeftAnti
        && anti_join.filter.is_none()
        && anti_join.null_equality == NullEquality::NullEqualsNothing
        && !anti_join.null_aware
        && pairs.join_type == JoinType::Inner
        && pairs.on.is_empty()
        && pairs.filter.is_none();
    is_supported.then_some((anti_join, pairs))
}

/// Whether the results of an aggregate for disjoint sets of rows can be merged.
fn is_mergeable(aggregate: &Expr) -> bool {
    let Expr::AggregateFunction(function) = aggregate.clone().unalias() else {
        return false;
    };
    let params = &function.params;
    !params.distinct
        && params.filter.is_none()
        && params.order_by.is_empty()
        && !aggregate.is_volatile()
}

/// The columns of an input of the cross join, each with the column of the listed pairs that it must
/// equal.
type Keys = Vec<(Column, Column)>;

/// Splits the keys of the anti join into those of the `groups` and those of the `rows`.
fn split_keys(
    join: &Join,
    groups: &LogicalPlan,
    rows: &LogicalPlan,
) -> Option<(Keys, Keys)> {
    let (mut group_keys, mut row_keys) = (Vec::new(), Vec::new());
    for (key, excluded) in &join.on {
        let (key, excluded) = (key.try_as_col()?, excluded.try_as_col()?);
        let (input, keys) = if groups.schema().has_column(key) {
            (groups, &mut group_keys)
        } else {
            (rows, &mut row_keys)
        };
        let data_type = input.schema().data_type(key).ok()?;
        if data_type != join.right.schema().data_type(excluded).ok()? {
            return None;
        }
        keys.push((key.clone(), excluded.clone()));
    }
    // Otherwise, all groups leave out the same rows, or a group leaves out either all rows or none.
    (!group_keys.is_empty() && !row_keys.is_empty()).then_some((group_keys, row_keys))
}

/// Computes the `columns` of `plan` on `input` alone, which is one input of the cross join below
/// `plan`. This evaluates the projections and decodings in between once per row of `input`, instead
/// of once per pair.
///
/// The result also has the `keys` of `input`, and their new names are returned. Returns `None` if a
/// column depends on the other input, too, or if it is random.
fn compute_on(
    input: &LogicalPlan,
    plan: &LogicalPlan,
    columns: &[Column],
    keys: Keys,
) -> DFResult<Option<(LogicalPlan, Keys)>> {
    match plan {
        LogicalPlan::Projection(projection) => {
            let exprs = columns.iter().map(|column| {
                let index = projection.schema.index_of_column(column)?;
                Ok(projection.expr[index].clone())
            });
            let exprs = exprs.collect::<DFResult<Vec<_>>>()?;
            if exprs.iter().any(Expr::is_volatile) {
                return Ok(None);
            }
            let needed = columns_of(&exprs);
            let computed = compute_on(input, &projection.input, &needed, keys)?;
            computed
                .map(|(plan, keys)| project(plan, exprs, keys, &[]))
                .transpose()
        }
        LogicalPlan::Extension(Extension { node }) => {
            let Some(decode) = node.as_any().downcast_ref::<DecodeObjectIdsNode>() else {
                return Ok(None);
            };
            let computed = compute_on(input, decode.input(), columns, keys)?;
            let Some((plan, keys)) = computed else {
                return Ok(None);
            };
            let mut decoded = columns.to_vec();
            decoded.retain(|column| decode.columns_to_decode().contains(column));
            if decoded.is_empty() {
                return Ok(Some((plan, keys)));
            }
            let exprs = columns.iter().cloned().map(Expr::Column).collect();
            let (plan, keys) = project(plan, exprs, keys, &decoded)?;
            let plan = extension(DecodeObjectIdsNode::try_new(plan, decoded)?);
            Ok(Some((plan, keys)))
        }
        LogicalPlan::Join(_) => {
            let schema = input.schema();
            if !columns.iter().all(|column| schema.has_column(column)) {
                return Ok(None);
            }
            let exprs = columns.iter().cloned().map(Expr::Column).collect();
            project(input.clone(), exprs, keys, &[]).map(Some)
        }
        _ => Ok(None),
    }
}

/// Projects `plan` to `exprs` and the `keys`.
///
/// A key gets a new name if it would otherwise be one of the `decoded` columns, or if another column
/// has its name.
fn project(
    plan: LogicalPlan,
    mut exprs: Vec<Expr>,
    mut keys: Keys,
    decoded: &[Column],
) -> DFResult<(LogicalPlan, Keys)> {
    for (key, _) in &mut keys {
        let column = Expr::Column(key.clone());
        let is_taken = exprs
            .iter()
            .any(|expr| *expr != column && expr.qualified_name().1 == key.name);
        if is_taken || decoded.contains(key) {
            key.name = format!("__key__{}", key.name);
            exprs.push(column.alias_qualified(key.relation.clone(), &key.name));
        } else if !exprs.contains(&column) {
            exprs.push(column);
        }
    }
    let all_columns = plan.schema().columns().into_iter().map(Expr::Column);
    if exprs.iter().cloned().eq(all_columns) {
        return Ok((plan, keys));
    }
    let plan = LogicalPlanBuilder::from(plan).project(exprs)?.build()?;
    Ok((plan, keys))
}

/// The columns that `exprs` refer to.
fn columns_of(exprs: &[Expr]) -> Vec<Column> {
    let columns = exprs.iter().flat_map(Expr::column_refs).cloned();
    columns.sorted().dedup().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::object_id::DecodeObjectIdsNode;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{Column, JoinType};
    use datafusion::functions::expr_fn::random;
    use datafusion::functions_aggregate::expr_fn::{count, count_distinct, max};
    use datafusion::logical_expr::{
        Expr, Extension, LogicalPlanBuilder, col, lit, table_scan,
    };
    use datafusion::optimizer::OptimizerContext;
    use insta::assert_snapshot;
    use std::sync::Arc;

    /// An aggregate over the pairs of a group and a row, except those listed for the group.
    ///
    /// By default, this is the plan of the following query.
    ///
    /// ```sparql
    /// SELECT ?feature (COUNT(?price) AS ?count) {
    ///   { SELECT DISTINCT ?feature { … } }
    ///   ?offer :product ?product ; :price ?price .
    ///   FILTER NOT EXISTS { ?product :feature ?feature }
    /// }
    /// GROUP BY ?feature
    /// ```
    struct Query {
        join_type: JoinType,
        /// The keys of the join of the groups and the rows.
        pair_keys: Vec<&'static str>,
        /// The keys of the join of the pairs and the listed ones.
        keys: Vec<(&'static str, &'static str)>,
        filter: Option<Expr>,
        /// The columns of the join that are decoded.
        decoded: Vec<Column>,
        /// The columns between the join and the aggregate.
        projection: Vec<Expr>,
        group_by: Vec<Expr>,
        aggregates: Vec<Expr>,
    }

    impl Default for Query {
        fn default() -> Self {
            Self {
                join_type: JoinType::LeftAnti,
                pair_keys: vec![],
                keys: vec![
                    ("groups.feature", "listed.feature"),
                    ("rows.product", "listed.product"),
                ],
                filter: None,
                decoded: vec![Column::new(Some("rows"), "price")],
                projection: vec![col("groups.feature"), col("rows.price")],
                group_by: vec![col("groups.feature")],
                aggregates: vec![count(col("rows.price"))],
            }
        }
    }

    impl Query {
        fn plan(self) -> LogicalPlan {
            let scan = |name: &str, columns: &[&str]| {
                let fields = columns
                    .iter()
                    .map(|name| Field::new(*name, DataType::Int32, true))
                    .collect::<Vec<_>>();
                table_scan(Some(name), &Schema::new(fields), None).unwrap()
            };
            let groups = scan("groups", &["feature", "vendor"]);
            let rows = scan("rows", &["product", "offer", "price", "vendor"]);
            let listed = scan("listed", &["feature", "product"]);

            let pair_keys = (self.pair_keys.clone(), self.pair_keys);
            let rows = rows.build().unwrap();
            let pairs = if pair_keys.0.is_empty() {
                groups.cross_join(rows)
            } else {
                groups.join(rows, JoinType::Inner, pair_keys, None)
            };
            let remaining = pairs
                .unwrap()
                .join(
                    listed.build().unwrap(),
                    self.join_type,
                    self.keys.into_iter().unzip(),
                    self.filter,
                )
                .unwrap()
                .build()
                .unwrap();
            let node = DecodeObjectIdsNode::try_new(remaining, self.decoded).unwrap();
            let decoded = LogicalPlan::Extension(Extension {
                node: Arc::new(node),
            });
            LogicalPlanBuilder::from(decoded)
                .project(self.projection)
                .unwrap()
                .aggregate(self.group_by, self.aggregates)
                .unwrap()
                .build()
                .unwrap()
        }

        /// The plan that the rule makes of this query, or `None` if it leaves the query alone.
        fn rewrite(self) -> Option<LogicalPlan> {
            let plan = self.plan();
            let rewritten = AggregateExceptRule
                .rewrite(plan.clone(), &OptimizerContext::new())
                .unwrap();
            if rewritten.transformed {
                assert_eq!(rewritten.data.schema(), plan.schema());
                Some(rewritten.data)
            } else {
                assert_eq!(rewritten.data, plan);
                None
            }
        }
    }

    #[test]
    fn replaces_all_pairs_of_a_group_and_a_row() {
        let plan = Query::default().rewrite().expect("the rule applies");
        assert_snapshot!(plan, @"
        AggregateExcept: groupBy=[[groups.feature]], aggr=[[count(rows.price)]], except=[[groups.feature = listed.feature, rows.product = listed.product]]
          Projection: groups.feature
            TableScan: groups
          DecodeObjectIds: columns=[rows.price]
            Projection: rows.price, rows.product
              TableScan: rows
          TableScan: listed
        ");
    }

    /// The rows are aggregated per key, so the key must stay a column next to the arguments.
    #[test]
    fn aggregates_can_use_the_key() {
        let query = Query {
            projection: vec![col("groups.feature"), col("rows.product")],
            aggregates: vec![count(col("rows.product")), count(lit(1))],
            ..Query::default()
        };
        assert_snapshot!(query.rewrite().expect("the rule applies"), @"
        AggregateExcept: groupBy=[[groups.feature]], aggr=[[count(rows.product), count(Int32(1))]], except=[[groups.feature = listed.feature, rows.product = listed.product]]
          Projection: groups.feature
            TableScan: groups
          Projection: rows.product
            TableScan: rows
          TableScan: listed
        ");
    }

    /// The listed pairs have ids, which the decoded key cannot be compared with.
    #[test]
    fn aggregates_can_use_the_decoded_key() {
        let query = Query {
            decoded: vec![Column::new(Some("rows"), "product")],
            projection: vec![col("groups.feature"), col("rows.product")],
            aggregates: vec![count(col("rows.product"))],
            ..Query::default()
        };
        assert_snapshot!(query.rewrite().expect("the rule applies"), @"
        AggregateExcept: groupBy=[[groups.feature]], aggr=[[count(rows.product)]], except=[[groups.feature = listed.feature, rows.__key__product = listed.product]]
          Projection: groups.feature
            TableScan: groups
          DecodeObjectIds: columns=[rows.product]
            Projection: rows.product, rows.product AS __key__product
              Projection: rows.product
                TableScan: rows
          TableScan: listed
        ");
    }

    #[test]
    fn follows_renamed_columns() {
        let query = Query {
            projection: vec![
                col("groups.feature").alias("f"),
                col("rows.price").alias("p"),
                col("rows.offer").alias("product"),
            ],
            group_by: vec![col("f")],
            aggregates: vec![count(col("p")), max(col("product"))],
            ..Query::default()
        };
        assert_snapshot!(query.rewrite().expect("the rule applies"), @"
        AggregateExcept: groupBy=[[f]], aggr=[[count(p), max(product)]], except=[[groups.feature = listed.feature, rows.__key__product = listed.product]]
          Projection: groups.feature AS f, groups.feature
            Projection: groups.feature
              TableScan: groups
          Projection: rows.price AS p, rows.offer AS product, rows.product AS __key__product
            DecodeObjectIds: columns=[rows.price]
              Projection: rows.offer, rows.price, rows.product
                TableScan: rows
          TableScan: listed
        ");
    }

    #[test]
    fn computes_columns_before_the_pairs() {
        let query = Query {
            projection: vec![
                (col("groups.feature") + col("groups.vendor")).alias("f"),
                (col("rows.offer") * lit(2)).alias("o"),
            ],
            group_by: vec![col("f")],
            aggregates: vec![count(col("o")), max(col("o"))],
            ..Query::default()
        };
        assert_snapshot!(query.rewrite().expect("the rule applies"), @"
        AggregateExcept: groupBy=[[f]], aggr=[[count(o), max(o)]], except=[[groups.feature = listed.feature, rows.product = listed.product]]
          Projection: groups.feature + groups.vendor AS f, groups.feature
            TableScan: groups
          Projection: rows.offer * Int32(2) AS o, rows.product
            Projection: rows.offer, rows.product
              TableScan: rows
          TableScan: listed
        ");
    }

    #[test]
    fn keeps_other_joins() {
        let join_type = JoinType::LeftSemi;
        assert_eq!(
            Query {
                join_type,
                ..Query::default()
            }
            .rewrite(),
            None
        );

        let filter = Some(col("rows.offer").gt(col("listed.product")));
        assert_eq!(
            Query {
                filter,
                ..Query::default()
            }
            .rewrite(),
            None
        );

        let pair_keys = vec!["vendor"];
        assert_eq!(
            Query {
                pair_keys,
                ..Query::default()
            }
            .rewrite(),
            None
        );
    }

    /// Without a key of the groups, all groups leave out the same rows. Without a key of the rows,
    /// a listed group leaves out all rows.
    #[test]
    fn needs_keys_of_both_the_groups_and_the_rows() {
        for key in Query::default().keys {
            let keys = vec![key];
            assert_eq!(
                Query {
                    keys,
                    ..Query::default()
                }
                .rewrite(),
                None
            );
        }
    }

    #[test]
    fn keeps_groups_that_depend_on_the_rows() {
        let query = Query {
            projection: vec![col("groups.feature"), col("rows.offer"), col("rows.price")],
            group_by: vec![col("groups.feature"), col("rows.offer")],
            ..Query::default()
        };
        assert_eq!(query.rewrite(), None);
    }

    /// Without groups, there is one row of results even if no row remains.
    #[test]
    fn keeps_an_aggregate_without_groups() {
        let query = Query {
            group_by: vec![],
            ..Query::default()
        };
        assert_eq!(query.rewrite(), None);
    }

    #[test]
    fn keeps_aggregates_that_are_no_function_of_the_rows() {
        for aggregate in [
            // All rows of a group have the same value.
            count(col("groups.feature")),
            // The states hold all distinct values.
            count_distinct(col("rows.price")),
        ] {
            let aggregates = vec![count(col("rows.price")), aggregate];
            assert_eq!(
                Query {
                    aggregates,
                    ..Query::default()
                }
                .rewrite(),
                None
            );
        }
    }

    #[test]
    fn keeps_columns_that_are_computed_from_the_pairs() {
        for computed in [
            col("groups.feature") + col("rows.offer"),
            // Each pair has a random number of its own.
            random(),
        ] {
            let query = Query {
                projection: vec![col("groups.feature"), computed.alias("x")],
                aggregates: vec![max(col("x"))],
                ..Query::default()
            };
            assert_eq!(query.rewrite(), None);
        }
    }
}
