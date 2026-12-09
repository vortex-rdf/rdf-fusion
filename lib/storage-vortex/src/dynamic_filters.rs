//! Translation of DataFusion's hash-join dynamic filters into vortex-rdf [`Keep`]s.
//!
//! `HashJoinExec` pushes the following filters to the probe side:
//! - `CollectLeft`: `col >= min AND col <= max AND col IN (SET) ([..])` (the IN list is missing if
//!   the build side has too many distinct values).
//! - `Partitioned`: `CASE hash(col) % n WHEN 0 THEN <filter of partition 0> ... ELSE false END`.
//!   A row matches the filter of at most one partition.
//!
//! Anything that is not understood is ignored, as keeps only need to be necessary conditions.

use datafusion::arrow::array::{Array, Int64Array};
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, DynamicFilterPhysicalExpr, InListExpr, Literal,
};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::joins::HashTableLookupExpr;
use std::collections::HashMap;
use std::sync::Arc;
use vortex_rdf_core::{Keep, QuadColumn, TermCode};

/// The maximum number of values of an IN list that becomes a [`Keep::set`].
pub(crate) const KEEP_SET_CAP: usize = 4096;

/// Returns whether `expr` contains a [`DynamicFilterPhysicalExpr`].
pub(crate) fn contains_dynamic_filter(expr: &Arc<dyn PhysicalExpr>) -> bool {
    !dynamic_filters(expr).is_empty()
}

/// Extracts the residual join `hash_lookup` predicates from the current values of `filters`.
///
/// When a hash join's build side is too large for an `IN` list, DataFusion pushes
/// `bounds AND hash_lookup` (or, for partitioned joins, a `CASE` whose branches contain
/// `hash_lookup`). The `bounds` become vortex-rdf range keeps; the `hash_lookup` conjuncts are
/// returned here so the scan can drop non-matching rows per batch before they reach the join.
pub(crate) fn hash_lookup_filters(
    filters: &[Arc<dyn PhysicalExpr>],
) -> datafusion::common::Result<Vec<Arc<dyn PhysicalExpr>>> {
    let mut residual = Vec::new();
    for filter in filters {
        collect_hash_lookups(filter, &mut residual)?;
    }
    Ok(residual)
}

fn collect_hash_lookups(
    expr: &Arc<dyn PhysicalExpr>,
    out: &mut Vec<Arc<dyn PhysicalExpr>>,
) -> datafusion::common::Result<()> {
    if let Some(dynamic) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
        collect_resolved_hash_lookups(&dynamic.current()?, out);
        return Ok(());
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::And
    {
        collect_hash_lookups(binary.left(), out)?;
        collect_hash_lookups(binary.right(), out)?;
    }
    Ok(())
}

fn collect_resolved_hash_lookups(
    expr: &Arc<dyn PhysicalExpr>,
    out: &mut Vec<Arc<dyn PhysicalExpr>>,
) {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::And
    {
        collect_resolved_hash_lookups(binary.left(), out);
        collect_resolved_hash_lookups(binary.right(), out);
        return;
    }
    if contains_hash_lookup(expr) {
        out.push(Arc::clone(expr));
    }
}

fn contains_hash_lookup(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let mut found = false;
    let _ = expr.apply(|node| {
        if node.is::<HashTableLookupExpr>() {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// Returns the keeps implied by the current values of the dynamic filters inside `filters`.
///
/// `columns` maps the output field names of the scan to quad columns.
pub(crate) fn keeps_from_dynamic_filters(
    filters: &[Arc<dyn PhysicalExpr>],
    columns: &HashMap<String, QuadColumn>,
) -> datafusion::common::Result<Vec<(QuadColumn, Keep)>> {
    let mut constraints = Constraints::default();
    for filter in filters {
        constraints = constraints.and(pushed_constraints(filter)?);
    }

    let mut keeps = Vec::new();
    for (name, constraint) in constraints.0 {
        let Some(column) = columns.get(&name) else {
            continue;
        };
        if let Some(keep) = constraint.into_keep() {
            keeps.push((*column, keep));
        }
    }
    keeps.sort_by_key(|(column, _)| *column as u8);
    Ok(keeps)
}

/// Returns the constraints of a pushed filter. Static parts are ignored: only dynamic filters
/// reachable through conjunctions are read, as anything below another operator (`NOT`, `OR`, ...)
/// is no necessary condition by itself.
fn pushed_constraints(
    expr: &Arc<dyn PhysicalExpr>,
) -> datafusion::common::Result<Constraints> {
    if expr.is::<DynamicFilterPhysicalExpr>() {
        return constraints_of(expr);
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::And
    {
        return Ok(
            pushed_constraints(binary.left())?.and(pushed_constraints(binary.right())?)
        );
    }
    Ok(Constraints::default())
}

/// Returns the dynamic filters inside `expr`, outermost first.
fn dynamic_filters(expr: &Arc<dyn PhysicalExpr>) -> Vec<Arc<dyn PhysicalExpr>> {
    let mut filters = Vec::new();
    // The closure never fails.
    let _ = expr.apply(|expr| {
        if expr.is::<DynamicFilterPhysicalExpr>() {
            filters.push(Arc::clone(expr));
            return Ok(TreeNodeRecursion::Jump);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    filters
}

/// A necessary condition on the values of one column.
#[derive(Debug, Clone, Default)]
struct Constraint {
    /// Inclusive bounds.
    range: Option<(i64, i64)>,
    /// The allowed values, sorted and deduplicated.
    set: Option<Vec<i64>>,
}

impl Constraint {
    fn and(self, other: Constraint) -> Constraint {
        let range = match (self.range, other.range) {
            (Some((a, b)), Some((c, d))) => Some((a.max(c), b.min(d))),
            (range, None) | (None, range) => range,
        };
        let set = match (self.set, other.set) {
            (Some(a), Some(b)) => Some(
                a.into_iter()
                    .filter(|value| b.binary_search(value).is_ok())
                    .collect(),
            ),
            (set, None) | (None, set) => set,
        };
        let set = match (set, range) {
            (Some(set), Some((lo, hi))) => Some(
                set.into_iter()
                    .filter(|value| (lo..=hi).contains(value))
                    .collect(),
            ),
            (set, _) => set,
        };
        Constraint { range, set }
    }

    fn into_keep(self) -> Option<Keep> {
        if let Some(set) = self.set
            && set.len() <= KEEP_SET_CAP
        {
            return Some(Keep::set(
                set.into_iter()
                    .filter(|value| *value >= 0)
                    .map(|value| value as TermCode),
            ));
        }
        let (lo, hi) = self.range?;
        // Ids are never negative, so an upper bound below zero keeps no code.
        let end = TermCode::try_from(hi).map_or(0, |hi| hi.saturating_add(1));
        Some(Keep::range(lo.max(0) as TermCode..end))
    }
}

/// The constraints of the columns of an expression.
#[derive(Debug, Clone, Default)]
struct Constraints(HashMap<String, Constraint>);

impl Constraints {
    fn and(mut self, other: Constraints) -> Constraints {
        for (name, constraint) in other.0 {
            let merged = match self.0.remove(&name) {
                Some(existing) => existing.and(constraint),
                None => constraint,
            };
            self.0.insert(name, merged);
        }
        self
    }

    fn single(name: &str, constraint: Constraint) -> Constraints {
        Constraints(HashMap::from([(name.to_owned(), constraint)]))
    }
}

/// Returns the constraints that every row matching `expr` fulfills.
///
/// A dynamic filter is replaced by its current value.
fn constraints_of(
    expr: &Arc<dyn PhysicalExpr>,
) -> datafusion::common::Result<Constraints> {
    if let Some(dynamic) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
        return constraints_of(&dynamic.current()?);
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        if *binary.op() == Operator::And {
            return Ok(
                constraints_of(binary.left())?.and(constraints_of(binary.right())?)
            );
        }
        return Ok(bound(binary).unwrap_or_default());
    }
    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        return Ok(in_list_constraints(in_list).unwrap_or_default());
    }
    if let Some(case) = expr.downcast_ref::<CaseExpr>() {
        return case_constraints(case);
    }
    Ok(Constraints::default())
}

fn int64(expr: &Arc<dyn PhysicalExpr>) -> Option<i64> {
    match expr.downcast_ref::<Literal>()?.value() {
        ScalarValue::Int64(value) => *value,
        _ => None,
    }
}

/// Translates `col op literal` and `literal op col`.
fn bound(binary: &BinaryExpr) -> Option<Constraints> {
    let (column, value, op) = if let Some(column) = binary.left().downcast_ref::<Column>()
    {
        (column, int64(binary.right())?, *binary.op())
    } else {
        let column = binary.right().downcast_ref::<Column>()?;
        let mirrored = match binary.op() {
            Operator::Gt => Operator::Lt,
            Operator::GtEq => Operator::LtEq,
            Operator::Lt => Operator::Gt,
            Operator::LtEq => Operator::GtEq,
            _ => return None,
        };
        (column, int64(binary.left())?, mirrored)
    };
    let range = match op {
        Operator::GtEq => (value, i64::MAX),
        Operator::Gt => (value.saturating_add(1), i64::MAX),
        Operator::LtEq => (i64::MIN, value),
        Operator::Lt => (i64::MIN, value.saturating_sub(1)),
        _ => return None,
    };
    Some(Constraints::single(
        column.name(),
        Constraint {
            range: Some(range),
            set: None,
        },
    ))
}

fn in_list_constraints(in_list: &InListExpr) -> Option<Constraints> {
    if in_list.negated() {
        return None;
    }
    if let Some(column) = in_list.expr().downcast_ref::<Column>() {
        let mut values = Vec::new();
        for value in in_list.list() {
            match value.downcast_ref::<Literal>()?.value() {
                ScalarValue::Int64(Some(value)) => values.push(*value),
                // A null value never matches.
                ScalarValue::Int64(None) => {}
                _ => return None,
            }
        }
        values.sort_unstable();
        values.dedup();
        return Some(Constraints::single(
            column.name(),
            Constraint {
                range: None,
                set: Some(values),
            },
        ));
    }

    let scalar_fn = in_list.expr().downcast_ref::<ScalarFunctionExpr>()?;
    if scalar_fn.name() != "struct" {
        return None;
    }
    struct_in_list_constraints(scalar_fn.args(), in_list.list())
}

/// Translates `struct(c0, c1, ...) IN (tuples)` into one sorted value set per column.
///
/// This admits a superset of the tuples (the Cartesian product of the per-column sets), which is
/// safe because the join above still checks exact tuple equality. Tuples containing any null
/// cannot match an equijoin and are skipped.
fn struct_in_list_constraints(
    args: &[Arc<dyn PhysicalExpr>],
    list: &[Arc<dyn PhysicalExpr>],
) -> Option<Constraints> {
    let columns: Vec<Option<&Column>> = args
        .iter()
        .map(|arg| arg.downcast_ref::<Column>())
        .collect();
    if columns.is_empty() || columns.iter().all(Option::is_none) {
        return None;
    }

    let mut per_col: Vec<Option<Vec<i64>>> =
        columns.iter().map(|col| col.map(|_| Vec::new())).collect();

    for value in list {
        match value.downcast_ref::<Literal>()?.value() {
            ScalarValue::Null => {}
            ScalarValue::Struct(struct_arr) => {
                if struct_arr.len() != 1 || struct_arr.num_columns() != columns.len() {
                    return None;
                }
                // A tuple with any null field cannot match under equijoin semantics.
                if struct_arr.is_null(0)
                    || struct_arr.columns().iter().any(|col| col.is_null(0))
                {
                    continue;
                }
                for (i, slot) in per_col.iter_mut().enumerate() {
                    let Some(values) = slot else {
                        continue;
                    };
                    if let Some(arr) =
                        struct_arr.column(i).as_any().downcast_ref::<Int64Array>()
                    {
                        values.push(arr.value(0));
                    } else {
                        *slot = None;
                    }
                }
            }
            _ => return None,
        }
    }

    let mut constraints = Constraints::default();
    for (col, values) in columns.into_iter().zip(per_col) {
        let (Some(col), Some(mut values)) = (col, values) else {
            continue;
        };
        values.sort_unstable();
        values.dedup();
        constraints = constraints.and(Constraints::single(
            col.name(),
            Constraint {
                range: None,
                set: Some(values),
            },
        ));
    }
    Some(constraints)
}

fn is_false(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>()
        .is_some_and(|literal| literal.value() == &ScalarValue::Boolean(Some(false)))
}

/// A row matches at most one branch, so a column is restricted to the union of its branches'
/// constraints, if every branch constrains it.
fn case_constraints(case: &CaseExpr) -> datafusion::common::Result<Constraints> {
    let branches = case
        .when_then_expr()
        .iter()
        .map(|(_, then)| then)
        .chain(case.else_expr())
        .filter(|branch| !is_false(branch))
        .map(constraints_of)
        .collect::<datafusion::common::Result<Vec<_>>>()?;
    let Some((first, rest)) = branches.split_first() else {
        return Ok(Constraints::default());
    };

    let mut result = Constraints::default();
    for name in first.0.keys() {
        let parts = std::iter::once(first)
            .chain(rest)
            .map(|branch| branch.0.get(name))
            .collect::<Option<Vec<_>>>();
        let Some(parts) = parts else {
            continue;
        };

        let set = parts
            .iter()
            .map(|part| part.set.as_ref())
            .collect::<Option<Vec<_>>>()
            .map(|sets| {
                let mut union = sets.into_iter().flatten().copied().collect::<Vec<_>>();
                union.sort_unstable();
                union.dedup();
                union
            });
        let range = parts
            .iter()
            .map(|part| part.range)
            .collect::<Option<Vec<_>>>()
            .and_then(|ranges| {
                ranges
                    .into_iter()
                    .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
            });
        if set.is_some() || range.is_some() {
            result.0.insert(name.clone(), Constraint { range, set });
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_expr::expressions::{NotExpr, col, in_list, lit};

    fn schema() -> Schema {
        Schema::new(vec![
            Field::new("subject", DataType::Int64, true),
            Field::new("object", DataType::Int64, true),
            Field::new("other", DataType::Int64, true),
        ])
    }

    fn columns() -> HashMap<String, QuadColumn> {
        HashMap::from([
            ("subject".to_owned(), QuadColumn::S),
            ("object".to_owned(), QuadColumn::O),
        ])
    }

    fn c(name: &str) -> Arc<dyn PhysicalExpr> {
        col(name, &schema()).unwrap()
    }

    fn int(value: i64) -> Arc<dyn PhysicalExpr> {
        lit(value)
    }

    fn bin(
        l: Arc<dyn PhysicalExpr>,
        op: Operator,
        r: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(l, op, r))
    }

    fn and(l: Arc<dyn PhysicalExpr>, r: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        bin(l, Operator::And, r)
    }

    fn within(name: &str, lo: i64, hi: i64) -> Arc<dyn PhysicalExpr> {
        and(
            bin(c(name), Operator::GtEq, int(lo)),
            bin(c(name), Operator::LtEq, int(hi)),
        )
    }

    fn is_in(name: &str, values: impl IntoIterator<Item = i64>) -> Arc<dyn PhysicalExpr> {
        in_list(
            c(name),
            values.into_iter().map(int).collect(),
            &false,
            &schema(),
        )
        .unwrap()
    }

    fn dynamic(expr: Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr> {
        let filter =
            DynamicFilterPhysicalExpr::new(vec![c("subject"), c("object")], lit(true));
        filter.update(expr).unwrap();
        Arc::new(filter)
    }

    fn keeps(expr: Arc<dyn PhysicalExpr>) -> Vec<(QuadColumn, Keep)> {
        keeps_from_dynamic_filters(&[dynamic(expr)], &columns()).unwrap()
    }

    fn case(branches: Vec<Arc<dyn PhysicalExpr>>) -> Arc<dyn PhysicalExpr> {
        case_else(branches, lit(false))
    }

    fn case_else(
        branches: Vec<Arc<dyn PhysicalExpr>>,
        otherwise: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        let when_then = branches
            .into_iter()
            .enumerate()
            .map(|(i, then)| (int(i as i64), then))
            .collect();
        Arc::new(
            CaseExpr::try_new(
                Some(bin(c("subject"), Operator::Modulo, int(2))),
                when_then,
                Some(otherwise),
            )
            .unwrap(),
        )
    }

    #[test]
    fn bounds_become_a_range() {
        assert_eq!(
            keeps(within("subject", 5, 9)),
            vec![(QuadColumn::S, Keep::Range(5, 10))]
        );
    }

    #[test]
    fn in_lists_become_sets() {
        assert_eq!(
            keeps(is_in("object", [7, 3, 7])),
            vec![(QuadColumn::O, Keep::set([3, 7]))]
        );
    }

    #[test]
    fn sets_win_over_bounds() {
        let expr = and(within("subject", 1, 9), is_in("subject", [2, 4, 11]));
        assert_eq!(keeps(expr), vec![(QuadColumn::S, Keep::set([2, 4]))]);
    }

    #[test]
    fn partitioned_case_unions_branches() {
        let sets = case(vec![is_in("subject", [1, 2]), is_in("subject", [5])]);
        assert_eq!(keeps(sets), vec![(QuadColumn::S, Keep::set([1, 2, 5]))]);

        let ranges = case(vec![within("subject", 1, 2), within("subject", 5, 6)]);
        assert_eq!(keeps(ranges), vec![(QuadColumn::S, Keep::Range(1, 7))]);
    }

    #[test]
    fn an_else_true_leaves_the_case_unconstrained() {
        // DataFusion emits `ELSE true` for canceled partitions: any row may match.
        let expr = case_else(
            vec![is_in("subject", [1, 2]), is_in("subject", [5])],
            lit(true),
        );
        assert_eq!(keeps(expr), vec![]);
    }

    #[test]
    fn a_non_false_else_is_unioned_like_a_branch() {
        // Range partitioning ends in `ELSE F_last`.
        let sets = case_else(
            vec![is_in("subject", [1, 2]), is_in("subject", [5])],
            is_in("subject", [9]),
        );
        assert_eq!(keeps(sets), vec![(QuadColumn::S, Keep::set([1, 2, 5, 9]))]);

        let ranges = case_else(
            vec![within("subject", 1, 2), within("subject", 5, 6)],
            within("subject", 8, 9),
        );
        assert_eq!(keeps(ranges), vec![(QuadColumn::S, Keep::Range(1, 10))]);
    }

    #[test]
    fn untranslatable_filters_are_ignored() {
        let over_cap = and(within("subject", 0, 4096), is_in("subject", 0..=4096));
        assert_eq!(keeps(over_cap), vec![(QuadColumn::S, Keep::Range(0, 4097))]);
        assert_eq!(keeps(is_in("other", [1])), vec![]);
        assert_eq!(keeps(Arc::new(NotExpr::new(is_in("subject", [1])))), vec![]);
        assert_eq!(keeps(lit(true)), vec![]);
    }

    #[test]
    fn reads_the_current_value() {
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![c("subject")],
            lit(true),
        ));
        let expr: Arc<dyn PhysicalExpr> = Arc::clone(&filter) as _;
        let filters = [expr];
        assert_eq!(
            keeps_from_dynamic_filters(&filters, &columns()).unwrap(),
            vec![]
        );
        filter.update(is_in("subject", [3])).unwrap();
        assert_eq!(
            keeps_from_dynamic_filters(&filters, &columns()).unwrap(),
            vec![(QuadColumn::S, Keep::set([3]))]
        );
    }

    #[test]
    fn nested_dynamic_filters_are_not_conjuncts() {
        let inner = || dynamic(is_in("subject", [3]));
        let not: Arc<dyn PhysicalExpr> = Arc::new(NotExpr::new(inner()));
        assert_eq!(
            keeps_from_dynamic_filters(&[not], &columns()).unwrap(),
            vec![]
        );
        let or = bin(
            inner(),
            Operator::Or,
            bin(c("object"), Operator::Eq, int(1)),
        );
        assert_eq!(
            keeps_from_dynamic_filters(&[or], &columns()).unwrap(),
            vec![]
        );
        // A dynamic filter below a conjunction is still read.
        let conjunction = and(bin(c("object"), Operator::Eq, int(1)), inner());
        assert_eq!(
            keeps_from_dynamic_filters(&[conjunction], &columns()).unwrap(),
            vec![(QuadColumn::S, Keep::set([3]))]
        );
    }

    #[test]
    fn one_sided_bounds_do_not_overflow() {
        let keeps = keeps(bin(c("subject"), Operator::GtEq, int(5)));
        assert_eq!(keeps.len(), 1);
        let Keep::Range(lo, hi) = keeps[0].1 else {
            panic!("expected a range");
        };
        assert_eq!(lo, 5);
        assert!(hi > i64::MAX as TermCode);
    }

    #[test]
    fn upper_bounds_below_zero_keep_no_code() {
        // Ids are never negative, so no row passes these filters.
        for expr in [
            bin(c("subject"), Operator::Lt, int(0)),
            bin(c("subject"), Operator::LtEq, int(-5)),
            within("subject", 5, -1),
        ] {
            let result = keeps(expr);
            assert!(
                matches!(result.as_slice(), [(QuadColumn::S, keep)] if keep.is_empty()),
                "{result:?}"
            );
        }
        // An upper bound of zero still keeps code 0.
        assert_eq!(
            keeps(bin(c("subject"), Operator::Lt, int(1))),
            vec![(QuadColumn::S, Keep::Range(0, 1))]
        );
    }

    #[test]
    fn ignores_static_filters() {
        let expr = bin(c("subject"), Operator::Eq, int(3));
        assert!(!contains_dynamic_filter(&expr));
        assert_eq!(
            keeps_from_dynamic_filters(&[expr], &columns()).unwrap(),
            vec![]
        );
        assert!(contains_dynamic_filter(&dynamic(lit(true))));
    }

    #[test]
    fn struct_in_list_splits_into_per_column_sets_and_skips_null_tuples() {
        use datafusion::arrow::array::StructArray;
        use datafusion::arrow::datatypes::Fields;
        use datafusion::config::ConfigOptions;
        use datafusion::functions::core::r#struct as struct_udf;

        let fields: Fields = vec![
            Field::new("c0", DataType::Int64, true),
            Field::new("c1", DataType::Int64, true),
        ]
        .into();
        let struct_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "struct",
            struct_udf(),
            vec![c("subject"), c("object")],
            Arc::new(Field::new("struct", DataType::Struct(fields.clone()), true)),
            Arc::new(ConfigOptions::default()),
        ));

        let tuples = Arc::new(
            StructArray::try_new(
                fields,
                vec![
                    Arc::new(Int64Array::from(vec![
                        Some(30),
                        Some(10),
                        Some(10),
                        None,
                        Some(99),
                    ])),
                    Arc::new(Int64Array::from(vec![
                        Some(4),
                        Some(2),
                        Some(4),
                        Some(7),
                        None,
                    ])),
                ],
                None,
            )
            .unwrap(),
        );
        let expr: Arc<dyn PhysicalExpr> = Arc::new(
            InListExpr::try_new_from_array(struct_expr, tuples, false, &schema())
                .unwrap(),
        );
        assert_eq!(
            keeps(expr),
            vec![
                (QuadColumn::S, Keep::set([10, 30])),
                (QuadColumn::O, Keep::set([2, 4])),
            ]
        );
    }
}
