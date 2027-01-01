//! The statistics of a scan, from the statistics of its matched view.

use crate::pattern::ResolvedPattern;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::stats::Precision;
use datafusion::common::{ScalarValue, Statistics};
use std::num::NonZeroUsize;
use vortex_rdf_core::{QuadColumn, SelectionKind, TermCode, ViewStatistics};

/// The fewest rows worth a partition of their own.
pub(crate) const MIN_ROWS_PER_PARTITION: NonZeroUsize =
    NonZeroUsize::new(65_536).unwrap();

/// The partitions of a scan of at most `rows` rows: one per `min_rows_per_partition` rows, at
/// most `target_partitions` and at least one.
pub(crate) fn partition_count(
    target_partitions: usize,
    rows: usize,
    min_rows_per_partition: NonZeroUsize,
) -> NonZeroUsize {
    NonZeroUsize::new(target_partitions.min(rows.div_ceil(min_rows_per_partition.get())))
        .unwrap_or(NonZeroUsize::MIN)
}

/// The statistics of one of `partitions` partitions of a scan with `statistics`: the row count
/// and byte size divided (rounded up), still inexact. `Exact(0)` stays `Exact(0)`. A column's
/// distinct count becomes a bound, at most the partition's rows.
pub(crate) fn partition_share(
    statistics: &Statistics,
    partitions: NonZeroUsize,
) -> Statistics {
    let share = |value: Precision<usize>| match value {
        Precision::Exact(0) => Precision::Exact(0),
        Precision::Exact(value) | Precision::Inexact(value) => {
            Precision::Inexact(value.div_ceil(partitions.get()))
        }
        Precision::Absent => Precision::Absent,
    };
    let mut statistics = statistics.clone();
    statistics.num_rows = share(statistics.num_rows);
    statistics.total_byte_size = share(statistics.total_byte_size);
    for column in &mut statistics.column_statistics {
        column.distinct_count =
            column.distinct_count.to_inexact().min(&statistics.num_rows);
    }
    statistics
}

/// The rows that the scan of a view with `stats`, the match of `pattern`, is planned with: the
/// view's count, or an estimate.
///
/// A repeated variable, as in `?x ex:knows ?x`, only keeps the rows whose columns hold the same
/// term, which the scan checks on the rows it reads. Of the column with more distinct values, one
/// value is taken to be that term.
pub(crate) fn planned_rows(stats: &ViewStatistics, pattern: &ResolvedPattern) -> usize {
    let values = |column: QuadColumn| {
        stats.distinct_counts[column as usize].map_or(1, |values| values.upper_bound)
    };
    pattern
        .equalities
        .iter()
        .fold(matched_rows(stats, pattern), |rows, (left, right)| {
            rows.div_ceil(values(*left).max(values(*right)).max(1))
        })
}

/// The rows of a view with `stats`, the match of `pattern`: the view's count, or an estimate.
///
/// A match of a predicate and an object that no index answers is only bounded by all of the
/// predicate's rows. With that bound, joins would start with the rarest predicate instead of the
/// rarest object. So every distinct object of the predicate is taken to have the same share of its
/// rows, which is too low for an object that is more common than the others.
///
/// The other bounds are used as they are: an index has found the object's rows, or they are in the
/// subject's run of the store, which is sorted by subject.
fn matched_rows(stats: &ViewStatistics, pattern: &ResolvedPattern) -> usize {
    if let Some(exact) = stats.rows.exact {
        return exact;
    }
    let bound = stats.rows.upper_bound;
    let object_found = pattern.subject.is_some()
        || !matches!(stats.selection, SelectionKind::All | SelectionKind::Range);
    match stats.distinct_counts[QuadColumn::O as usize] {
        Some(objects) if pattern.object.is_some() && !object_found => {
            bound.div_ceil(objects.upper_bound.max(1))
        }
        _ => bound,
    }
}

/// The statistics of a scan that emits the outputs of `pattern` (the fields of `schema`) from its
/// view with `stats`, and every row of that view when `whole_view`.
///
/// The row count is that of [`planned_rows`], and exact when vortex-rdf knows the view's count
/// exactly and the scan emits the whole view. DataFusion then answers a `COUNT` over the scan from
/// the statistics, without running it, and rdf-fusion's `COUNT` turns that number into an RDF
/// integer. A provably empty view (at most 0 rows) reports `Exact(0)` in any case.
///
/// Only the graph ids are ever NULL (in the default graph), so the other columns report an exact
/// null count of 0, which lets `COUNT(?x)` be answered from the statistics too.
///
/// Each `Int64` id takes 8 bytes. A column's min and max ids are the view's code bounds for the
/// column, when known, and its distinct count is the view's (a view whose match bound a predicate
/// knows its subjects' and objects'), at most the rows. DataFusion estimates joins with it, so a
/// non-unique join key, such as an `rdf:type` object, no longer counts as unique.
///
/// The distinct count is never exact, even when vortex-rdf knows it exactly: DataFusion's joins
/// pass an exact one on although they drop rows, and a `COUNT(DISTINCT ?x)` over the join would
/// be answered with it.
pub(crate) fn scan_statistics(
    stats: &ViewStatistics,
    schema: &SchemaRef,
    pattern: &ResolvedPattern,
    whole_view: bool,
) -> Statistics {
    let statistics = Statistics::new_unknown(schema);
    if stats.rows.upper_bound == 0 {
        return statistics
            .with_num_rows(Precision::Exact(0))
            .with_total_byte_size(Precision::Exact(0));
    }

    let rows = planned_rows(stats, pattern);
    let num_rows = match stats.rows.exact {
        Some(_) if whole_view => Precision::Exact(rows),
        _ => Precision::Inexact(rows),
    };
    let bytes = rows
        .saturating_mul(schema.fields().len())
        .saturating_mul(size_of::<i64>());
    let mut statistics = statistics
        .with_num_rows(num_rows)
        .with_total_byte_size(Precision::Inexact(bytes));
    for (column, output) in statistics
        .column_statistics
        .iter_mut()
        .zip(&pattern.outputs)
    {
        if output.column != QuadColumn::G {
            column.null_count = Precision::Exact(0);
        }
        if let Some((min, max)) = stats.code_bounds[output.column as usize] {
            column.min_value = Precision::Inexact(id(min));
            column.max_value = Precision::Inexact(id(max));
        }
        if let Some(distinct) = stats.distinct_counts[output.column as usize] {
            column.distinct_count = Precision::Inexact(distinct.upper_bound.min(rows));
        }
    }
    statistics
}

/// The `Int64` id of `code`.
fn id(code: TermCode) -> ScalarValue {
    ScalarValue::Int64(Some(code as i64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern::OutputColumn;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use futures::stream;
    use rdf_fusion_common::NamedNode;
    use std::sync::Arc;
    use vortex_rdf_core::{
        DistinctCountHint, LayoutStrategy, RowCountHint, SelectionKind, VortexRdfStore,
    };

    /// Statistics with `rows` and `code_bounds`. The others are an empty store's, which has no
    /// distinct counts: the tests that need some set them.
    fn view(
        rows: RowCountHint,
        code_bounds: [Option<(TermCode, TermCode)>; 4],
    ) -> ViewStatistics {
        let empty = tokio::runtime::Runtime::new()
            .expect("a runtime")
            .block_on(VortexRdfStore::from_quads(
                stream::empty(),
                LayoutStrategy::Dictionary,
                vec![],
            ))
            .expect("an empty store builds");
        let mut statistics = empty.view_statistics();
        statistics.rows = rows;
        statistics.code_bounds = code_bounds;
        statistics
    }

    fn inexact_id(code: i64) -> Precision<ScalarValue> {
        Precision::Inexact(ScalarValue::Int64(Some(code)))
    }

    /// A pattern without constants that emits the columns `o` and `g`.
    fn object_and_graph() -> (SchemaRef, ResolvedPattern) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("o", DataType::Int64, false),
            Field::new("g", DataType::Int64, true),
        ]));
        let outputs = vec![
            OutputColumn {
                column: QuadColumn::O,
                name: "o".to_owned(),
            },
            OutputColumn {
                column: QuadColumn::G,
                name: "g".to_owned(),
            },
        ];
        let pattern = ResolvedPattern {
            subject: None,
            predicate: None,
            object: None,
            graph: None,
            graph_keep: None,
            default_graph: None,
            outputs,
            equalities: vec![],
        };
        (schema, pattern)
    }

    /// The code bounds, indexed s, p, o, g; the graph's are unknown.
    const BOUNDS: [Option<(TermCode, TermCode)>; 4] =
        [Some((1, 2)), None, Some((3, 9)), None];

    #[test]
    fn ids_take_eight_bytes_within_the_code_bounds() {
        let (schema, pattern) = object_and_graph();
        let statistics = scan_statistics(
            &view(RowCountHint::exact(5), BOUNDS),
            &schema,
            &pattern,
            true,
        );
        assert_eq!(statistics.total_byte_size, Precision::Inexact(5 * 2 * 8));
        assert_eq!(statistics.column_statistics[0].min_value, inexact_id(3));
        assert_eq!(statistics.column_statistics[0].max_value, inexact_id(9));
        assert_eq!(statistics.column_statistics[1].min_value, Precision::Absent);
        assert_eq!(statistics.column_statistics[1].max_value, Precision::Absent);

        let empty = scan_statistics(
            &view(RowCountHint::at_most(0), BOUNDS),
            &schema,
            &pattern,
            true,
        );
        assert_eq!(empty.total_byte_size, Precision::Exact(0));
    }

    #[test]
    fn only_a_whole_view_with_a_known_count_counts_exactly() {
        let (schema, pattern) = object_and_graph();
        let rows = |hint, whole_view| {
            scan_statistics(&view(hint, BOUNDS), &schema, &pattern, whole_view).num_rows
        };
        assert_eq!(rows(RowCountHint::exact(5), true), Precision::Exact(5));
        // The scan drops rows from its view (by a residual check or a keep).
        assert_eq!(rows(RowCountHint::exact(5), false), Precision::Inexact(5));
        // The view's filter is still to be run.
        assert_eq!(rows(RowCountHint::at_most(7), true), Precision::Inexact(7));
        // Nothing comes out of an empty view.
        assert_eq!(rows(RowCountHint::at_most(0), false), Precision::Exact(0));
    }

    #[test]
    fn only_an_object_still_to_be_found_shares_out_the_predicates_rows() {
        use SelectionKind::{All, Ids, PendingIndexRun, Range};
        let (_, unbound) = object_and_graph();
        let node = NamedNode::new_unchecked("http://ex/a");
        let object = ResolvedPattern {
            object: Some(node.clone().into()),
            ..unbound.clone()
        };
        let both = ResolvedPattern {
            subject: Some(node.into()),
            ..object.clone()
        };
        let rows = |rows, selection, objects: Option<usize>, pattern| {
            let mut stats = view(rows, BOUNDS);
            stats.selection = selection;
            stats.distinct_counts[QuadColumn::O as usize] =
                objects.map(DistinctCountHint::at_most);
            planned_rows(&stats, pattern)
        };
        let at_most = RowCountHint::at_most;
        // 10 rows with 4 objects: 2.5 each. The range is what a file's zone maps leave of the
        // store, and still holds other objects.
        assert_eq!(rows(at_most(10), All, Some(4), &object), 3);
        assert_eq!(rows(at_most(10), Range, Some(4), &object), 3);
        assert_eq!(rows(at_most(0), All, Some(0), &object), 0);
        // A count is no estimate.
        assert_eq!(rows(RowCountHint::exact(10), All, Some(4), &object), 10);
        // An index has found the object's rows, or they are in the subject's run.
        assert_eq!(rows(at_most(10), Ids, Some(4), &object), 10);
        assert_eq!(rows(at_most(10), PendingIndexRun, Some(4), &object), 10);
        assert_eq!(rows(at_most(10), Range, Some(4), &both), 10);
        // There is no object to find, or nothing is known of the objects.
        assert_eq!(rows(at_most(10), All, Some(4), &unbound), 10);
        assert_eq!(rows(at_most(10), All, None, &object), 10);
    }

    #[test]
    fn a_repeated_variable_has_the_rows_of_one_of_its_values() {
        use QuadColumn::{G, O, S};
        let (_, unbound) = object_and_graph();
        let rows = |rows, distinct_counts: [Option<usize>; 2], equalities: &[_]| {
            let mut stats = view(rows, BOUNDS);
            stats.distinct_counts[S as usize] =
                distinct_counts[0].map(DistinctCountHint::at_most);
            stats.distinct_counts[O as usize] =
                distinct_counts[1].map(DistinctCountHint::exact);
            let pattern = ResolvedPattern {
                equalities: equalities.to_vec(),
                ..unbound.clone()
            };
            planned_rows(&stats, &pattern)
        };
        let exact = RowCountHint::exact(101);
        // `?x ex:p ?x`: a subject is one of the 10 objects, or an object one of the 10 subjects.
        assert_eq!(rows(exact, [Some(2), Some(10)], &[(S, O)]), 11);
        assert_eq!(rows(exact, [Some(10), Some(2)], &[(S, O)]), 11);
        assert_eq!(rows(exact, [Some(10), None], &[(S, O)]), 11);
        let bound = RowCountHint::at_most(101);
        assert_eq!(rows(bound, [Some(10), Some(2)], &[(S, O)]), 11);
        // `GRAPH ?x { ?x ex:p ?x }` checks two columns against the first.
        assert_eq!(rows(exact, [Some(10), Some(2)], &[(G, S), (G, O)]), 6);
        // Nothing is known of the values, or no variable is repeated.
        assert_eq!(rows(exact, [None, None], &[(S, O)]), 101);
        assert_eq!(rows(exact, [Some(10), Some(2)], &[]), 101);
    }

    /// The distinct counts of the scan's `o` and `g` columns, for a view of 5 rows (exactly) whose
    /// objects take `objects` values.
    fn distinct_counts(
        objects: DistinctCountHint,
        whole_view: bool,
    ) -> [Precision<usize>; 2] {
        let (schema, pattern) = object_and_graph();
        let mut stats = view(RowCountHint::exact(5), BOUNDS);
        stats.distinct_counts[QuadColumn::O as usize] = Some(objects);
        let statistics = scan_statistics(&stats, &schema, &pattern, whole_view);
        [0, 1].map(|column| statistics.column_statistics[column].distinct_count)
    }

    #[test]
    fn distinct_counts_are_never_exact() {
        for whole_view in [true, false] {
            assert_eq!(
                distinct_counts(DistinctCountHint::exact(3), whole_view),
                [Precision::Inexact(3), Precision::Absent]
            );
        }
        assert_eq!(
            distinct_counts(DistinctCountHint::at_most(4), true),
            [Precision::Inexact(4), Precision::Absent]
        );
    }

    #[test]
    fn a_partition_holds_at_most_its_rows_in_distinct_values() {
        let (schema, pattern) = object_and_graph();
        let mut stats = view(RowCountHint::exact(5), BOUNDS);
        stats.distinct_counts[QuadColumn::O as usize] = Some(DistinctCountHint::exact(4));
        let whole = scan_statistics(&stats, &schema, &pattern, true);
        let distinct = |partitions| {
            partition_share(&whole, NonZeroUsize::new(partitions).expect("partitions"))
                .column_statistics[0]
                .distinct_count
        };
        assert_eq!(distinct(1), Precision::Inexact(4));
        assert_eq!(distinct(2), Precision::Inexact(3));
    }

    #[test]
    fn only_graph_ids_can_be_null() {
        let (schema, pattern) = object_and_graph();
        let statistics = scan_statistics(
            &view(RowCountHint::at_most(7), BOUNDS),
            &schema,
            &pattern,
            false,
        );
        assert_eq!(
            statistics.column_statistics[0].null_count,
            Precision::Exact(0)
        );
        // The default graph's ids are NULL.
        assert_eq!(
            statistics.column_statistics[1].null_count,
            Precision::Absent
        );
    }
}
