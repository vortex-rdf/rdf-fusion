//! Conversions from vortex-rdf code buffers to rdf-fusion's Int64 object ids.

use datafusion::arrow::array::Int64Array;
use datafusion::arrow::buffer::{
    BooleanBuffer, Buffer as ArrowBuffer, NullBuffer, ScalarBuffer,
};
use vortex_buffer::Buffer;
use vortex_rdf_core::TermCode;

/// Reinterprets the `u64` codes as `Int64` ids without copying the values.
///
/// The bytes pass through `bytes::Bytes`, which owns them on both sides: Vortex builds against
/// a newer arrow major than DataFusion here, so its own arrow conversion yields a buffer of the
/// wrong arrow.
pub(crate) fn codes_to_ids(codes: Buffer<TermCode>) -> Int64Array {
    // An empty vortex buffer has a dangling, under-aligned pointer that arrow rejects, so it
    // gets a fresh (aligned) empty buffer instead.
    if codes.is_empty() {
        return Int64Array::new(ScalarBuffer::from(Vec::new()), None);
    }
    let len = codes.len();
    let bytes = ArrowBuffer::from(codes.into_byte_buffer().into_bytes());
    let values = ScalarBuffer::new(bytes, 0, len);
    Int64Array::new(values, None)
}

/// Like [`codes_to_ids`], but the `default_graph` code (if any) becomes NULL.
pub(crate) fn graph_codes_to_ids(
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
pub(crate) fn equality_mask(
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
