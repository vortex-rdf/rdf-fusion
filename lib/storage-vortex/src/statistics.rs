//! The statistics of a scan, from the statistics of its matched view.

use crate::pattern::OutputColumn;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::stats::Precision;
use datafusion::common::{ScalarValue, Statistics};
use std::num::NonZeroUsize;
use vortex_rdf_core::{TermCode, ViewStatistics};

/// The fewest rows worth a partition of their own.
pub(crate) const MIN_ROWS_PER_PARTITION: usize = 65_536;

/// The partitions of a scan of at most `rows` rows: one per `min_rows_per_partition` rows, at
/// most `target_partitions` and at least one.
pub(crate) fn partition_count(
    target_partitions: usize,
    rows: usize,
    min_rows_per_partition: NonZeroUsize,
) -> usize {
    target_partitions
        .min(rows.div_ceil(min_rows_per_partition.get()))
        .max(1)
}

/// The statistics of one of `partitions` partitions of a scan with `statistics`: the row count
/// and byte size divided (rounded up), still inexact. `Exact(0)` stays `Exact(0)`.
pub(crate) fn partition_share(statistics: &Statistics, partitions: usize) -> Statistics {
    let share = |value: Precision<usize>| match value {
        Precision::Exact(0) => Precision::Exact(0),
        Precision::Exact(value) | Precision::Inexact(value) => {
            Precision::Inexact(value.div_ceil(partitions.max(1)))
        }
        Precision::Absent => Precision::Absent,
    };
    let mut statistics = statistics.clone();
    statistics.num_rows = share(statistics.num_rows);
    statistics.total_byte_size = share(statistics.total_byte_size);
    statistics
}

/// The statistics of a scan that stops after `fetch` rows of `row_bytes` bytes each: the row
/// count and byte size capped, still inexact. `Exact(0)` stays `Exact(0)`.
pub(crate) fn limit_statistics(
    statistics: &Statistics,
    fetch: usize,
    row_bytes: usize,
) -> Statistics {
    let cap = |value: Precision<usize>, limit: usize| match value {
        Precision::Exact(0) => Precision::Exact(0),
        Precision::Exact(value) | Precision::Inexact(value) => {
            Precision::Inexact(value.min(limit))
        }
        Precision::Absent => Precision::Absent,
    };
    let mut statistics = statistics.clone();
    statistics.num_rows = cap(statistics.num_rows, fetch);
    statistics.total_byte_size =
        cap(statistics.total_byte_size, fetch.saturating_mul(row_bytes));
    statistics
}

/// The statistics of a scan that emits `outputs` (the fields of `schema`) from a view with
/// `stats`.
///
/// A non-empty scan reports an inexact row count, also when vortex-rdf knows the count exactly.
/// Otherwise, DataFusion would fold aggregates like `COUNT` into plain literals, which are not RDF
/// terms. Only a provably empty view (at most 0 rows) reports `Exact(0)`.
///
/// Each `Int64` id takes 8 bytes. A column's min and max ids are the view's code bounds for the
/// column, when known.
pub(crate) fn scan_statistics(
    stats: &ViewStatistics,
    schema: &SchemaRef,
    outputs: &[OutputColumn],
) -> Statistics {
    let statistics = Statistics::new_unknown(schema);
    if stats.rows.upper_bound == 0 {
        return statistics
            .with_num_rows(Precision::Exact(0))
            .with_total_byte_size(Precision::Exact(0));
    }

    let rows = stats.rows.exact.unwrap_or(stats.rows.upper_bound);
    let bytes = rows
        .saturating_mul(schema.fields().len())
        .saturating_mul(size_of::<i64>());
    let mut statistics = statistics
        .with_num_rows(Precision::Inexact(rows))
        .with_total_byte_size(Precision::Inexact(bytes));
    for (column, output) in statistics.column_statistics.iter_mut().zip(outputs) {
        if let Some((min, max)) = stats.code_bounds[output.column as usize] {
            column.min_value = Precision::Inexact(id(min));
            column.max_value = Precision::Inexact(id(max));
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
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;
    use vortex_rdf_core::{QuadColumn, RowCountHint, SelectionKind};

    fn view(
        rows: RowCountHint,
        code_bounds: [Option<(TermCode, TermCode)>; 4],
    ) -> ViewStatistics {
        ViewStatistics {
            rows,
            sort_order: None,
            code_bounds,
            selection: SelectionKind::All,
            served_component: None,
            pending_filter: false,
            tombstones: 0,
            tail_rows: 0,
            file_backed: false,
            generation: 0,
        }
    }

    fn inexact_id(code: i64) -> Precision<ScalarValue> {
        Precision::Inexact(ScalarValue::Int64(Some(code)))
    }

    #[test]
    fn ids_take_eight_bytes_within_the_code_bounds() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("o", DataType::Int64, false),
            Field::new("g", DataType::Int64, true),
        ]));
        let outputs = [
            OutputColumn {
                column: QuadColumn::O,
                name: "o".to_owned(),
            },
            OutputColumn {
                column: QuadColumn::G,
                name: "g".to_owned(),
            },
        ];
        // The bounds are indexed s, p, o, g; the graph's are unknown.
        let bounds = [Some((1, 2)), None, Some((3, 9)), None];

        let exact =
            scan_statistics(&view(RowCountHint::exact(5), bounds), &schema, &outputs);
        assert_eq!(exact.num_rows, Precision::Inexact(5));
        assert_eq!(exact.total_byte_size, Precision::Inexact(5 * 2 * 8));
        assert_eq!(exact.column_statistics[0].min_value, inexact_id(3));
        assert_eq!(exact.column_statistics[0].max_value, inexact_id(9));
        assert_eq!(exact.column_statistics[1].min_value, Precision::Absent);
        assert_eq!(exact.column_statistics[1].max_value, Precision::Absent);

        let bound =
            scan_statistics(&view(RowCountHint::at_most(7), bounds), &schema, &outputs);
        assert_eq!(bound.num_rows, Precision::Inexact(7));

        let empty =
            scan_statistics(&view(RowCountHint::at_most(0), bounds), &schema, &outputs);
        assert_eq!(empty.num_rows, Precision::Exact(0));
        assert_eq!(empty.total_byte_size, Precision::Exact(0));
    }
}
