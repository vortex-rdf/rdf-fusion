use crate::object_id::gather::gather;
use datafusion::arrow::array::{Array, ArrayRef, RecordBatch, UInt32Array};
use datafusion::arrow::compute::{concat, take};
use datafusion::arrow::datatypes::{FieldRef, Schema};
use datafusion::common::HashMap;
use datafusion::common::hash_utils::{RandomState, create_hashes};
use datafusion::config::ConfigOptions;
use datafusion::execution::memory_pool::MemoryReservation;
use datafusion::execution::memory_pool::proxy::VecAllocExt;
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::aggregates::group_values::{
    GroupValues, new_group_values,
};
use datafusion::physical_plan::aggregates::order::GroupClustering;
use rdf_fusion_common::DFResult;
use std::sync::Arc;

/// Decodes object ids with the decoding function of the storage.
pub(super) struct ObjectIdDecoder {
    udf: Arc<ScalarUDF>,
    id_field: FieldRef,
    term_field: FieldRef,
    config_options: Arc<ConfigOptions>,
}

impl ObjectIdDecoder {
    pub fn try_new(
        udf: Arc<ScalarUDF>,
        id_field: FieldRef,
        config_options: Arc<ConfigOptions>,
    ) -> DFResult<Self> {
        let term_field = udf.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[Arc::clone(&id_field)],
            scalar_arguments: &[],
        })?;
        Ok(Self {
            udf,
            id_field,
            term_field,
            config_options,
        })
    }

    pub async fn decode(&self, ids: &ArrayRef) -> DFResult<ArrayRef> {
        let args = ScalarFunctionArgs {
            args: vec![ColumnarValue::Array(Arc::clone(ids))],
            arg_fields: vec![Arc::clone(&self.id_field)],
            number_rows: ids.len(),
            return_field: Arc::clone(&self.term_field),
            config_options: Arc::clone(&self.config_options),
        };
        let terms = match self.udf.as_async() {
            None => self.udf.invoke_with_args(args)?,
            Some(udf) => udf.invoke_async_with_args(args).await?,
        };
        terms.into_array(ids.len())
    }
}

/// An expression whose only input column is a decoded object id.
pub(super) struct TermExpr {
    decoder: ObjectIdDecoder,
    expr: Arc<dyn PhysicalExpr>,
}

impl TermExpr {
    pub fn new(decoder: ObjectIdDecoder, expr: Arc<dyn PhysicalExpr>) -> Self {
        Self { decoder, expr }
    }

    async fn evaluate(&self, ids: &ArrayRef) -> DFResult<ArrayRef> {
        let terms = self.decoder.decode(ids).await?;
        let schema = Schema::new(vec![Arc::clone(&self.decoder.term_field)]);
        let batch = RecordBatch::try_new(Arc::new(schema), vec![terms])?;
        self.expr.evaluate(&batch)?.into_array(ids.len())
    }
}

/// Evaluates an expression on the terms of object ids.
///
/// Once most rows repeat an id, it remembers the result of each id. Looking an id up costs less than
/// decoding and evaluating it again, but more than evaluating an id that never comes back.
pub(super) struct TermEvaluator {
    expr: TermExpr,
    /// The number of rows since the results were last forgotten.
    rows: usize,
    repeats: RepeatEstimate,
    known: Option<KnownResults>,
    reservation: MemoryReservation,
}

impl TermEvaluator {
    pub fn new(expr: TermExpr, reservation: MemoryReservation) -> Self {
        Self {
            expr,
            rows: 0,
            repeats: RepeatEstimate::default(),
            known: None,
            reservation,
        }
    }

    pub async fn evaluate(&mut self, ids: &ArrayRef) -> DFResult<ArrayRef> {
        self.rows += ids.len() - ids.null_count();
        let known = match &mut self.known {
            Some(known) => known,
            None => {
                self.repeats.add(ids)?;
                if !self.repeats.outnumber_new_ids() {
                    return self.expr.evaluate(ids).await;
                }
                let known = KnownResults::try_new(&self.expr.decoder.id_field)?;
                self.known.insert(known)
            }
        };

        let (numbers, new_rows) = known.number(ids)?;
        if !new_rows.is_empty() {
            let new_ids = take(ids, &new_rows, None)?;
            known.push(self.expr.evaluate(&new_ids).await?)?;
        }
        let results = known.gather(&numbers)?;

        let are_new_ids_frequent = 2 * known.len() > self.rows;
        if are_new_ids_frequent || self.reservation.try_resize(known.size()).is_err() {
            self.forget();
        }
        Ok(results)
    }

    fn forget(&mut self) {
        self.rows = 0;
        self.repeats = RepeatEstimate::default();
        self.known = None;
        self.reservation.free();
    }
}

/// Estimates from a sample of the ids how many rows repeat the id of an earlier row.
#[derive(Default)]
struct RepeatEstimate {
    /// The number of rows of each sampled id, by the hash of the id.
    rows: HashMap<u64, usize>,
    /// The sample consists of the ids whose hash has none of these bits.
    excluded_bits: u64,
}

impl RepeatEstimate {
    const MAX_SAMPLED_IDS: usize = 1_024;

    fn add(&mut self, ids: &ArrayRef) -> DFResult<()> {
        let mut hashes = vec![0; ids.len()];
        create_hashes([ids], &RandomState::with_seed(0), &mut hashes)?;

        for (row, hash) in hashes.into_iter().enumerate() {
            // Decoding a null is cheap. Hence, nulls do not count as repeated ids.
            if hash & self.excluded_bits != 0 || ids.is_null(row) {
                continue;
            }
            *self.rows.entry(hash).or_default() += 1;
            if self.rows.len() > Self::MAX_SAMPLED_IDS {
                self.excluded_bits = self.excluded_bits << 1 | 1;
                self.rows.retain(|hash, _| hash & self.excluded_bits == 0);
            }
        }
        Ok(())
    }

    /// Whether at least half of the rows repeat an id.
    fn outnumber_new_ids(&self) -> bool {
        let rows = self.rows.values().sum::<usize>();
        rows > 0 && rows >= 2 * self.rows.len()
    }
}

/// The results of object ids.
struct KnownResults {
    /// Numbers the distinct ids.
    ids: Box<dyn GroupValues>,
    /// The chunk and the row of the result of each id, by its number.
    locations: Vec<(usize, usize)>,
    chunks: Vec<ArrayRef>,
    chunks_size: usize,
}

impl KnownResults {
    /// Shorter chunks are merged, as every chunk takes time and memory.
    const MIN_CHUNK_LEN: usize = 1_024;

    fn try_new(id_field: &FieldRef) -> DFResult<Self> {
        let schema = Arc::new(Schema::new(vec![Arc::clone(id_field)]));
        Ok(Self {
            ids: new_group_values(schema, &GroupClustering::None)?,
            locations: Vec::new(),
            chunks: Vec::new(),
            chunks_size: 0,
        })
    }

    fn len(&self) -> usize {
        self.locations.len()
    }

    fn size(&self) -> usize {
        self.ids.size() + self.locations.allocated_size() + self.chunks_size
    }

    /// Returns the number of the id in each row, and one row for each new id.
    fn number(&mut self, ids: &ArrayRef) -> DFResult<(Vec<usize>, UInt32Array)> {
        let known = self.len();
        let mut numbers = Vec::with_capacity(ids.len());
        self.ids.intern(&[Arc::clone(ids)], &mut numbers)?;

        let mut new_rows = vec![0; self.ids.len() - known];
        for (row, &number) in numbers.iter().enumerate() {
            if number >= known {
                new_rows[number - known] = row as u32;
            }
        }
        Ok((numbers, new_rows.into()))
    }

    /// Adds the results of the new ids.
    fn push(&mut self, mut results: ArrayRef) -> DFResult<()> {
        let mut start = 0;
        if let Some(last) = self.chunks.pop_if(|last| last.len() < Self::MIN_CHUNK_LEN) {
            start = last.len();
            self.chunks_size -= last.get_array_memory_size();
            results = concat(&[&last, &results])?;
        }

        let chunk = self.chunks.len();
        self.locations
            .extend((start..results.len()).map(|row| (chunk, row)));
        self.chunks_size += results.get_array_memory_size();
        self.chunks.push(results);
        Ok(())
    }

    /// The results of the ids with the given `numbers`.
    fn gather(&self, numbers: &[usize]) -> DFResult<ArrayRef> {
        let chunks = self.chunks.iter().map(|c| c.as_ref()).collect::<Vec<_>>();
        let locations = numbers
            .iter()
            .map(|&number| self.locations[number])
            .collect::<Vec<_>>();
        gather(&chunks, &locations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        FixedSizeBinaryArray, Int32Array, Int64Array, StringArray,
    };
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion::logical_expr::{Volatility, create_udf};
    use datafusion::physical_expr::expressions::Column;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Evaluates the text of an id, and counts the ids that it evaluates.
    struct CountingEvaluator {
        evaluator: TermEvaluator,
        evaluated: Arc<AtomicUsize>,
        pool: Arc<dyn MemoryPool>,
    }

    impl CountingEvaluator {
        fn new() -> Self {
            Self::with_pool(UnboundedMemoryPool::default())
        }

        fn with_pool(pool: impl MemoryPool + 'static) -> Self {
            let pool = Arc::new(pool) as Arc<dyn MemoryPool>;
            let reservation = MemoryConsumer::new("test").register(&pool);
            let evaluated = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&evaluated);
            let decode = create_udf(
                "decode",
                vec![DataType::Int64],
                DataType::Utf8,
                Volatility::Immutable,
                Arc::new(move |args: &[ColumnarValue]| {
                    let ids = ColumnarValue::values_to_arrays(args)?;
                    counter.fetch_add(ids[0].len(), Ordering::Relaxed);
                    args[0].cast_to(&DataType::Utf8, None)
                }),
            );
            let id_field = Arc::new(Field::new("id", DataType::Int64, true));
            let decoder =
                ObjectIdDecoder::try_new(Arc::new(decode), id_field, Arc::default());
            let text = Arc::new(Column::new("decode(id)", 0));
            let expr = TermExpr::new(decoder.unwrap(), text);
            Self {
                evaluator: TermEvaluator::new(expr, reservation),
                evaluated,
                pool,
            }
        }

        /// Checks the results of a batch and returns how many ids were evaluated for it.
        async fn evaluate(&mut self, ids: Vec<Option<i64>>) -> usize {
            let before = self.evaluated.load(Ordering::Relaxed);
            let texts = ids
                .iter()
                .map(|id| id.map(|id| id.to_string()))
                .collect::<StringArray>();
            let ids = Arc::new(Int64Array::from(ids)) as ArrayRef;

            let results = self.evaluator.evaluate(&ids).await.unwrap();

            assert_eq!(&results, &(Arc::new(texts) as ArrayRef));
            self.evaluated.load(Ordering::Relaxed) - before
        }
    }

    #[tokio::test]
    async fn evaluates_repeated_ids_once() {
        let mut evaluator = CountingEvaluator::new();

        let ids = [7, 0, 3, 7, 0, 3, 3, 7].map(|id| (id != 0).then_some(id));
        assert_eq!(evaluator.evaluate(ids.to_vec()).await, 3);
        // Three known ids and a new one.
        let ids = [Some(3), Some(5), Some(7), None, Some(5)];
        assert_eq!(evaluator.evaluate(ids.to_vec()).await, 1);
        assert_eq!(evaluator.evaluate(ids.to_vec()).await, 0);
    }

    #[tokio::test]
    async fn evaluates_ids_directly_if_they_hardly_repeat() {
        let mut evaluator = CountingEvaluator::new();

        // Every fourth row repeats an id.
        let ids = (0..3_000).chain(0..1_000).map(Some).collect();
        assert_eq!(evaluator.evaluate(ids).await, 4_000);
    }

    #[tokio::test]
    async fn does_not_count_unbound_rows_as_repeated_ids() {
        let mut evaluator = CountingEvaluator::new();

        let ids = (0..4_000).map(|row| (row % 2 == 0).then_some(row));
        assert_eq!(evaluator.evaluate(ids.collect()).await, 4_000);
    }

    #[tokio::test]
    async fn remembers_results_once_ids_repeat_across_batches() {
        let mut evaluator = CountingEvaluator::new();

        // The same 20,000 ids over and over again. No batch repeats an id by itself.
        let mut evaluated = Vec::new();
        for batch in 0..10 {
            let rows = batch * 8_192..(batch + 1) * 8_192;
            let ids = rows.map(|row| Some(row * 7_919 % 20_000)).collect();
            evaluated.push(evaluator.evaluate(ids).await);
        }

        // Directly until half of the rows repeat, and once more to remember the results.
        assert_eq!(evaluated[..4], [8_192; 4]);
        assert_eq!(evaluated[4..].iter().sum::<usize>(), 20_000);
    }

    #[tokio::test]
    async fn forgets_the_results_once_most_rows_bring_a_new_id() {
        let mut evaluator = CountingEvaluator::new();

        let ids = (0..8_192).map(|row| Some(row % 10)).collect();
        assert_eq!(evaluator.evaluate(ids).await, 10);
        assert!(evaluator.pool.reserved() > 0);

        for batch in 1..=2 {
            let ids = (batch * 8_192..(batch + 1) * 8_192).map(Some).collect();
            assert_eq!(evaluator.evaluate(ids).await, 8_192);
        }
        assert_eq!(evaluator.pool.reserved(), 0);
    }

    #[tokio::test]
    async fn forgets_the_results_if_the_memory_does_not_suffice() {
        let mut evaluator = CountingEvaluator::with_pool(GreedyMemoryPool::new(1));

        for _ in 0..2 {
            let ids = (0..8_192).map(|row| Some(row % 10)).collect();
            assert_eq!(evaluator.evaluate(ids).await, 10);
            assert_eq!(evaluator.pool.reserved(), 0);
        }
    }

    #[tokio::test]
    async fn collects_the_results_of_small_batches_in_few_chunks() {
        let mut evaluator = CountingEvaluator::new();
        assert_eq!(evaluator.evaluate(vec![Some(0); 10_000]).await, 1);

        for id in 1..3_000 {
            assert_eq!(evaluator.evaluate(vec![Some(id), Some(id / 2)]).await, 1);
        }

        assert_eq!(evaluator.evaluator.known.unwrap().chunks.len(), 3);
    }

    #[test]
    fn numbers_ids_of_every_type() {
        let binary = FixedSizeBinaryArray::try_from_iter([b"aa", b"bb", b"aa"].iter());
        let ids: [ArrayRef; 3] = [
            Arc::new(Int32Array::from(vec![7, 8, 7])),
            Arc::new(Int64Array::from(vec![7, 8, 7])),
            Arc::new(binary.unwrap()),
        ];
        for ids in ids {
            let field = Arc::new(Field::new("id", ids.data_type().clone(), true));
            let mut known = KnownResults::try_new(&field).unwrap();

            let (numbers, new_rows) = known.number(&ids).unwrap();

            assert_eq!(numbers, [0, 1, 0]);
            let new_ids = take(&ids, &new_rows, None).unwrap();
            assert_eq!(&new_ids, &ids.slice(0, 2));
        }
    }
}
