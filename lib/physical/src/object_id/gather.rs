use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, UnionArray};
use datafusion::arrow::compute::interleave;
use datafusion::arrow::datatypes::{DataType, UnionFields, UnionMode};
use rdf_fusion_common::DFResult;
use std::sync::Arc;

/// Like arrow's [`interleave`], returns the `rows` of the `chunks`, given as `(chunk, row)` pairs.
///
/// Arrow copies Booleans and unions, such as the results of filters and typed values, one row at a
/// time. This function is several times faster for them.
pub(super) fn gather(
    chunks: &[&dyn Array],
    rows: &[(usize, usize)],
) -> DFResult<ArrayRef> {
    match chunks[0].data_type() {
        DataType::Boolean => {
            let chunks = chunks.iter().map(|c| c.as_boolean()).collect::<Vec<_>>();
            let values = rows.iter().map(|&(chunk, row)| {
                let chunk = chunks[chunk];
                chunk.is_valid(row).then(|| chunk.value(row))
            });
            Ok(Arc::new(values.collect::<BooleanArray>()))
        }
        DataType::Union(fields, UnionMode::Dense) => gather_unions(fields, chunks, rows),
        _ => Ok(interleave(chunks, rows)?),
    }
}

/// Gathers the values of each type in the order of the `rows`.
fn gather_unions(
    fields: &UnionFields,
    chunks: &[&dyn Array],
    rows: &[(usize, usize)],
) -> DFResult<ArrayRef> {
    let chunks = chunks.iter().map(|c| c.as_union()).collect::<Vec<_>>();

    let type_id_count = fields.iter().map(|(type_id, _)| type_id + 1).max();
    let mut values = vec![Vec::new(); type_id_count.unwrap_or(0) as usize];
    let mut type_ids = Vec::with_capacity(rows.len());
    let mut offsets = Vec::with_capacity(rows.len());
    for &(chunk, row) in rows {
        let type_id = chunks[chunk].type_id(row);
        let values = &mut values[type_id as usize];
        type_ids.push(type_id);
        offsets.push(values.len() as i32);
        values.push((chunk, chunks[chunk].value_offset(row)));
    }

    let children = fields.iter().map(|(type_id, _)| {
        let chunks = chunks.iter().map(|c| c.child(type_id).as_ref());
        gather(&chunks.collect::<Vec<_>>(), &values[type_id as usize])
    });
    Ok(Arc::new(UnionArray::try_new(
        fields.clone(),
        type_ids.into(),
        Some(offsets.into()),
        children.collect::<DFResult<_>>()?,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Int32Array, StringArray};
    use datafusion::arrow::datatypes::Field;

    /// Checks the rows of three chunks in an order that repeats some and leaves out others.
    fn gather_some_rows(chunks: [ArrayRef; 3]) -> ArrayRef {
        let chunks = chunks.iter().map(|c| c.as_ref()).collect::<Vec<_>>();
        let rows = (0..100)
            .map(|i| (i * 7 % 3, i * 11 % chunks[i * 7 % 3].len()))
            .collect::<Vec<_>>();

        let gathered = gather(&chunks, &rows).unwrap();

        assert_eq!(&gathered, &interleave(&chunks, &rows).unwrap());
        assert_eq!(
            gather(&chunks, &[]).unwrap().as_ref(),
            chunks[0].slice(0, 0).as_ref()
        );
        gathered
    }

    #[test]
    fn gathers_booleans() {
        gather_some_rows([
            Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
            Arc::new(BooleanArray::from(vec![true, false])),
            Arc::new(BooleanArray::new_null(1)),
        ]);
    }

    #[test]
    fn gathers_other_arrays() {
        gather_some_rows([
            Arc::new(StringArray::from(vec![Some("a"), None, Some("c")])),
            Arc::new(StringArray::from(vec!["d", "e"])),
            Arc::new(StringArray::new_null(1)),
        ]);
    }

    /// A dense union of numbers and texts, whose type ids are not the positions of its fields.
    fn numbers_and_texts(
        type_ids: Vec<i8>,
        numbers: Vec<Option<i32>>,
        texts: Vec<&str>,
    ) -> ArrayRef {
        let fields = UnionFields::try_new(
            [5, 2],
            [
                Field::new("number", DataType::Int32, true),
                Field::new("text", DataType::Utf8, false),
            ],
        );
        let children = vec![
            Arc::new(Int32Array::from(numbers)) as ArrayRef,
            Arc::new(StringArray::from(texts)),
        ];
        dense_union(fields.unwrap(), type_ids, children)
    }

    fn dense_union(
        fields: UnionFields,
        type_ids: Vec<i8>,
        children: Vec<ArrayRef>,
    ) -> ArrayRef {
        let offsets = (0..type_ids.len())
            .map(|row| {
                type_ids[..row]
                    .iter()
                    .filter(|id| **id == type_ids[row])
                    .count()
            })
            .map(|offset| offset as i32)
            .collect();
        let union = UnionArray::try_new(fields, type_ids.into(), Some(offsets), children)
            .unwrap();
        Arc::new(union)
    }

    #[test]
    fn gathers_unions_and_only_the_values_they_need() {
        let gathered = gather_some_rows([
            numbers_and_texts(vec![5, 2, 5, 5], vec![Some(1), None, Some(3)], vec!["a"]),
            numbers_and_texts(vec![2, 2], vec![], vec!["b", "c"]),
            numbers_and_texts(vec![5, 2, 2, 5], vec![Some(4), None], vec!["d", "e"])
                .slice(1, 2),
        ]);

        // The values of each type have the order of the rows.
        let gathered = gathered.as_union();
        for type_id in [5, 2] {
            let offsets = (0..gathered.len())
                .filter(|&row| gathered.type_id(row) == type_id)
                .map(|row| gathered.value_offset(row))
                .collect::<Vec<_>>();
            assert_eq!(offsets, (0..offsets.len()).collect::<Vec<_>>());
            assert_eq!(gathered.child(type_id).len(), offsets.len());
        }
    }

    #[test]
    fn gathers_nested_unions() {
        let nest = |type_ids: Vec<i8>, inner: ArrayRef, flags: Vec<bool>| {
            let fields = UnionFields::try_new(
                [0, 1],
                [
                    Field::new("inner", inner.data_type().clone(), false),
                    Field::new("flag", DataType::Boolean, false),
                ],
            );
            let flags = Arc::new(BooleanArray::from(flags));
            dense_union(fields.unwrap(), type_ids, vec![inner, flags])
        };
        gather_some_rows([
            nest(
                vec![0, 1, 0],
                numbers_and_texts(vec![5, 2], vec![None], vec!["a"]),
                vec![true],
            ),
            nest(
                vec![1, 1],
                numbers_and_texts(vec![], vec![], vec![]),
                vec![false, true],
            ),
            nest(
                vec![0],
                numbers_and_texts(vec![5], vec![Some(7)], vec![]),
                vec![],
            ),
        ]);
    }
}
