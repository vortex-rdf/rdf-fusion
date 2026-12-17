//! The batches of a scan: its code chunks as `Int64` id columns.

use crate::pattern::ResolvedPattern;
use datafusion::arrow::array::{
    ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchOptions,
};
use datafusion::arrow::buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use datafusion::arrow::compute::filter_record_batch;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result as DFResult;
use datafusion::common::cast::as_boolean_array;
use datafusion::common::instant::Instant;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{Count, Time};
use futures::{Stream, StreamExt};
use std::sync::Arc;
use vortex_buffer::Buffer;
use vortex_rdf_core::{CodeChunkStream, QuadColumn, TermCode};

/// Turns the code chunks of a scan's read columns into batches of its schema.
pub(super) struct ChunkBatches {
    schema: SchemaRef,
    /// Per output column: its position among the read columns, and whether it is the graph.
    outputs: Vec<(usize, bool)>,
    /// The residual equalities, as pairs of positions among the read columns.
    equalities: Vec<(usize, usize)>,
    default_graph: Option<TermCode>,
    rows_read: Count,
    elapsed_compute: Time,
}

impl ChunkBatches {
    pub(super) fn new(
        schema: SchemaRef,
        resolved: &ResolvedPattern,
        read_columns: &[QuadColumn],
        default_graph: Option<TermCode>,
        rows_read: Count,
        elapsed_compute: Time,
    ) -> Self {
        let position = |column: QuadColumn| {
            read_columns
                .iter()
                .position(|read| *read == column)
                .expect("the read columns hold every output and equality column")
        };
        Self {
            schema,
            outputs: resolved
                .outputs
                .iter()
                .map(|output| (position(output.column), output.column == QuadColumn::G))
                .collect(),
            equalities: resolved
                .equalities
                .iter()
                .map(|&(left, right)| (position(left), position(right)))
                .collect(),
            default_graph,
            rows_read,
            elapsed_compute,
        }
    }

    /// The batch of `chunk`, which holds one buffer per read column, filtered by `residual_filters`.
    pub(super) fn batch(
        &self,
        chunk: Vec<Buffer<TermCode>>,
        residual_filters: &[Arc<dyn PhysicalExpr>],
    ) -> DFResult<RecordBatch> {
        let rows = chunk.first().map_or(0, Buffer::len);
        self.rows_read.add(rows);
        let _timer = self.elapsed_compute.timer();

        let mask = equality_mask(&chunk, &self.equalities);
        // Cloning a buffer shares its bytes, so the ids still reuse them.
        let columns = self
            .outputs
            .iter()
            .map(|&(position, is_graph)| {
                let codes = chunk[position].clone();
                let ids = if is_graph {
                    graph_codes_to_ids(codes, self.default_graph)
                } else {
                    codes_to_ids(codes)
                };
                Arc::new(ids) as ArrayRef
            })
            .collect();
        // The row count is needed when no column is emitted (e.g., for `COUNT(*)`).
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let mut batch = RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &options,
        )?;
        if let Some(mask) = mask {
            batch = filter_record_batch(&batch, &BooleanArray::new(mask, None))?;
        }
        filter_batch(batch, residual_filters)
    }
}

/// Evaluates `filters` on `batch` in order, returning only rows for which every filter is true.
fn filter_batch(
    mut batch: RecordBatch,
    filters: &[Arc<dyn PhysicalExpr>],
) -> DFResult<RecordBatch> {
    for filter in filters {
        if batch.num_rows() == 0 {
            break;
        }
        let mask = filter.evaluate(&batch)?.into_array(batch.num_rows())?;
        let mask = as_boolean_array(&mask)?;
        batch = filter_record_batch(&batch, mask)?;
    }
    Ok(batch)
}

/// `chunks`, adding to `wait` the time from asking for each chunk until it is there.
pub(super) fn timed(
    mut chunks: CodeChunkStream,
    wait: Time,
) -> impl Stream<Item = vortex_rdf_core::Result<Vec<Buffer<TermCode>>>> + Send {
    let mut asked: Option<Instant> = None;
    futures::stream::poll_fn(move |cx| {
        let start = *asked.get_or_insert_with(Instant::now);
        let poll = chunks.poll_next_unpin(cx);
        if poll.is_ready() {
            wait.add_elapsed(start);
            asked = None;
        }
        poll
    })
}

/// Reinterprets the `u64` codes as `Int64` ids without copying the values.
fn codes_to_ids(codes: Buffer<TermCode>) -> Int64Array {
    let bytes = codes.into_arrow_scalar_buffer().into_inner();
    Int64Array::new(ScalarBuffer::from(bytes), None)
}

/// Like [`codes_to_ids`], but the `default_graph` code (if any) becomes NULL.
fn graph_codes_to_ids(
    codes: Buffer<TermCode>,
    default_graph: Option<TermCode>,
) -> Int64Array {
    let nulls = default_graph.map(|default| {
        NullBuffer::new(BooleanBuffer::collect_bool(codes.len(), |i| {
            codes[i] != default
        }))
    });
    let ids = codes_to_ids(codes);
    Int64Array::new(ids.values().clone(), nulls)
}

/// True exactly where every `(a, b)` pair of columns holds equal codes; `None` without pairs.
fn equality_mask(
    columns: &[Buffer<TermCode>],
    pairs: &[(usize, usize)],
) -> Option<BooleanBuffer> {
    let pair_mask = |a: usize, b: usize| {
        let (left, right) = (&columns[a], &columns[b]);
        BooleanBuffer::collect_bool(left.len(), |i| left[i] == right[i])
    };
    let (&(first_a, first_b), rest) = pairs.split_first()?;
    let mut mask = pair_mask(first_a, first_b);
    for &(a, b) in rest {
        mask = &mask & &pair_mask(a, b);
    }
    Some(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Array;
    use vortex_buffer::buffer;

    #[test]
    fn codes_to_ids_reuses_the_code_buffer() {
        let codes: Buffer<u64> = buffer![0u64, 1, 2, 4_294_967_295];
        let ptr = codes.as_ptr() as usize;
        let ids = codes_to_ids(codes);
        assert_eq!(ids.values().as_ptr() as usize, ptr);
        assert_eq!(ids.values().as_ref(), &[0i64, 1, 2, 4_294_967_295]);
        assert_eq!(ids.null_count(), 0);
        assert_eq!(codes_to_ids(Buffer::<u64>::empty()).len(), 0);
    }
    #[test]
    fn default_graph_codes_become_null() {
        let ids = graph_codes_to_ids(buffer![0u64, 5, 0, 7], Some(0));
        assert_eq!(
            ids.iter().collect::<Vec<_>>(),
            vec![None, Some(5), None, Some(7)]
        );
    }
    #[test]
    fn without_a_default_graph_code_zero_stays() {
        let ids = graph_codes_to_ids(buffer![0u64, 5], None);
        assert_eq!(ids.iter().collect::<Vec<_>>(), vec![Some(0), Some(5)]);
    }
    #[test]
    fn equality_mask_keeps_equal_rows() {
        let mask = equality_mask(&[buffer![1u64, 2, 3], buffer![1u64, 5, 3]], &[(0, 1)])
            .unwrap();
        assert_eq!(mask.iter().collect::<Vec<_>>(), vec![true, false, true]);
        assert!(equality_mask(&[buffer![1u64]], &[]).is_none());
    }
}
