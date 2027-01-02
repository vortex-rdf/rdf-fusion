use crate::error::RdfFusionServerError;
use crate::repositories::query::results::streaming::{
    WRITE_BUFFER_SIZE, stream_response,
};
use axum::body::Bytes;
use axum::response::Response;
use datafusion::arrow::array::RecordBatch;
use datafusion::common::runtime::SpawnedTask;
use futures::{StreamExt, TryStreamExt, stream};
use rdf_fusion::common::{TermRef, ThinResult, Variable};
use rdf_fusion::encoding::plain_term::decoders::DefaultPlainTermDecoder;
use rdf_fusion::encoding::plain_term::{PLAIN_TERM_ENCODING, PlainTermArray};
use rdf_fusion::encoding::{TermDecoder, TermEncoding};
use rdf_fusion::execution::results::{
    QueryResultsFormat, QueryResultsSerializer, QuerySolutionStream,
    WriterSolutionsSerializer,
};
use rdf_fusion::execution::sparql::QueryEvaluationError;
use std::io::Write;
use std::sync::Arc;
use tokio::runtime::Handle;

/// The maximum number of tasks that serialize batches of the same answer.
///
/// Each of them holds a serialized batch in memory while the client is slower. Eight tasks already
/// write enough to fill a 10 Gbit/s link.
const MAX_SERIALIZER_TASKS: usize = 8;

/// Serializes `solutions` according to `format` into a streamed response.
///
/// Several tasks serialize a batch each, as a single thread would limit how fast a large answer can
/// be sent. The batches are still sent in their order.
///
/// See [`stream_response`] for how errors are reported.
pub async fn serialize_solutions(
    solutions: QuerySolutionStream,
    format: QueryResultsFormat,
) -> Result<Response, RdfFusionServerError> {
    let num_workers = Handle::current().metrics().num_workers();
    let num_tasks = num_workers.min(MAX_SERIALIZER_TASKS);
    serialize_solutions_with_tasks(solutions, format, num_tasks).await
}

/// Like [`serialize_solutions`], with up to `num_tasks` tasks that serialize a batch each.
async fn serialize_solutions_with_tasks(
    solutions: QuerySolutionStream,
    format: QueryResultsFormat,
    num_tasks: usize,
) -> Result<Response, RdfFusionServerError> {
    stream_response(format.media_type(), move |sender| async move {
        let variables = solutions.variables().to_vec();
        let serializer = Arc::new(BatchSerializer::try_new(format, variables)?);
        let mut batches = solutions.into_record_batch_stream()?;

        let mut writer = sender.writer();
        writer.write_all(&serializer.header)?;

        // Most answers have a single batch, which is not worth another task.
        let first_batch = batches.next().await.transpose()?;
        let first_batch = first_batch.map(|batch| serializer.serialize(&batch));
        let other_batches = batches
            .map(|batch| {
                let serializer = Arc::clone(&serializer);
                SpawnedTask::spawn(async move { serializer.serialize(&batch?) })
            })
            .buffered(num_tasks)
            .map(|batch| batch?);
        let mut batches = stream::iter(first_batch).chain(other_batches);

        let mut is_first = true;
        while let Some(batch) = batches.try_next().await? {
            if batch.is_empty() {
                continue;
            }
            if !is_first {
                writer.write_all(serializer.separator())?;
            }
            // Copying all large batches would noticeably slow down the response. Only the first one
            // is copied, so that it is sent together with the header.
            if is_first || batch.len() < WRITE_BUFFER_SIZE {
                writer.write_all(&batch)?;
                sender.maybe_flush().await?;
            } else {
                writer.flush()?;
                sender.maybe_flush().await?;
                sender.send(batch).await?;
            }
            is_first = false;
        }

        writer.write_all(&serializer.footer)?;
        writer.flush()?;
        Ok(())
    })
    .await
}

/// Serializes the batches of an answer independently of each other.
struct BatchSerializer {
    format: QueryResultsFormat,
    variables: Vec<Variable>,
    /// What precedes the first solution.
    header: Vec<u8>,
    /// What follows the last solution.
    footer: Vec<u8>,
}

impl BatchSerializer {
    fn try_new(
        format: QueryResultsFormat,
        variables: Vec<Variable>,
    ) -> anyhow::Result<Self> {
        let mut header = Vec::new();
        // As it is not finished, this writes only the header.
        let _ = QueryResultsSerializer::from_format(format)
            .serialize_solutions_to_writer(&mut header, variables.clone())?;
        let mut footer = QueryResultsSerializer::from_format(format)
            .serialize_solutions_to_writer(Vec::new(), variables.clone())?
            .finish()?;
        footer.drain(..header.len());
        Ok(Self {
            format,
            variables,
            header,
            footer,
        })
    }

    /// Serializes the solutions in `batch`, without the header and the footer.
    fn serialize(&self, batch: &RecordBatch) -> anyhow::Result<Bytes> {
        let mut bytes = Vec::new();
        let mut serializer = QueryResultsSerializer::from_format(self.format)
            .serialize_solutions_to_writer(&mut bytes, self.variables.clone())?;
        handle_record_batch(&mut serializer, &self.variables, batch)?;
        Ok(Bytes::from(bytes).slice(self.header.len()..))
    }

    /// What separates the last solution of a batch from the first one of the next batch.
    fn separator(&self) -> &'static [u8] {
        match self.format {
            QueryResultsFormat::Json => b",",
            // The solutions in the other formats do not depend on their position.
            _ => b"",
        }
    }
}

fn handle_record_batch<W: Write>(
    serializer: &mut WriterSolutionsSerializer<W>,
    variables: &[Variable],
    record_batch: &RecordBatch,
) -> anyhow::Result<()> {
    let arrays = create_plain_term_arrays(variables, record_batch)?;
    let mut iterators = get_term_iterators(&arrays);

    // We iterate directly, zipping iterators to avoid creating a new `Vec` allocation for every row.
    for _ in 0..record_batch.num_rows() {
        let solution = variables
            .iter()
            .zip(&mut iterators)
            .filter_map(|(var, it)| {
                it.next()
                    .expect("Length known")
                    .ok()
                    .map(|term| (var.as_ref(), term))
            });

        serializer.serialize(solution)?;
    }

    Ok(())
}

/// Extracts a vector of [PlainTermArray] from the underlying [RecordBatch].
fn create_plain_term_arrays(
    variables: &[Variable],
    record_batch: &RecordBatch,
) -> Result<Vec<PlainTermArray>, QueryEvaluationError> {
    variables
        .iter()
        .map(|v| {
            let arr = record_batch.column_by_name(v.as_str()).ok_or_else(|| {
                QueryEvaluationError::InternalError(format!(
                    "Cannot find variable '{v}' in the result set."
                ))
            })?;

            PLAIN_TERM_ENCODING
                .try_new_array(Arc::clone(arr))
                .map_err(|_| {
                    QueryEvaluationError::InternalError(
                        "Failed to convert column to PlainTermEncoding".to_owned(),
                    )
                })
        })
        .collect()
}

/// Create a new [TermRef] iterator over each of the [PlainTermArray].
fn get_term_iterators(
    arrays: &[PlainTermArray],
) -> Vec<impl Iterator<Item = ThinResult<TermRef<'_>>>> {
    arrays
        .iter()
        .map(DefaultPlainTermDecoder::decode_terms)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::error_message;
    use crate::repositories::query::results::test_utils::{
        body_frames, failing_solutions,
    };
    use axum::http::StatusCode;
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::common::DataFusionError;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use rdf_fusion::common::{Literal, NamedNode, Term, ThinError, VariableRef};
    use rdf_fusion::encoding::plain_term::PlainTermEncoding;
    use rdf_fusion::encoding::plain_term::encoders::DefaultPlainTermEncoder;
    use rdf_fusion::encoding::{EncodingArray, TermEncoder};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn test_error_in_first_batch_is_internal() {
        let result =
            serialize_solutions(failing_solutions(&[]), QueryResultsFormat::Csv).await;

        let Err(RdfFusionServerError::Internal(error)) = result else {
            panic!("Expected an internal error");
        };
        assert!(error_message(&error).contains("boom"));
    }

    #[tokio::test]
    async fn test_error_after_small_first_batch_is_internal() {
        // The rows of the first batch are still buffered when the error occurs.
        let solutions = failing_solutions(&[&["http://example.org/a"]]);
        let result = serialize_solutions(solutions, QueryResultsFormat::Csv).await;

        let Err(RdfFusionServerError::Internal(error)) = result else {
            panic!("Expected an internal error");
        };
        assert!(error_message(&error).contains("boom"));
    }

    #[tokio::test]
    async fn test_error_after_first_chunk_is_appended() {
        let iris = (0..WRITE_BUFFER_SIZE / 20)
            .map(|i| format!("http://example.org/{i}"))
            .collect::<Vec<_>>();
        let iris = iris.iter().map(String::as_str).collect::<Vec<_>>();
        let solutions = failing_solutions(&[&iris]);
        let response = serialize_solutions(solutions, QueryResultsFormat::Csv)
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let frames = body_frames(response).await;
        let [first, .., trailer, error] = frames.as_slice() else {
            panic!("Unexpected frames: {frames:?}");
        };
        assert!(first.starts_with("s\r\nhttp://example.org/0\r\n"));
        assert!(trailer.starts_with("\n\n") && trailer.contains("boom"));
        assert!(error.starts_with("<error:") && error.contains("boom"));
        // All rows precede the error.
        let rows = frames[..frames.len() - 2].concat();
        assert_eq!(rows.lines().count(), iris.len() + 1);
    }

    #[tokio::test]
    async fn test_error_in_a_later_batch_follows_all_rows() {
        let iris = (0..WRITE_BUFFER_SIZE / 20)
            .map(|i| format!("http://example.org/{i}"))
            .collect::<Vec<_>>();
        let iris = iris.iter().map(String::as_str).collect::<Vec<_>>();
        let solutions = failing_solutions(&[&iris, &iris, &[], &iris]);
        let response =
            serialize_solutions_with_tasks(solutions, QueryResultsFormat::Csv, 3)
                .await
                .unwrap();

        let frames = body_frames(response).await;
        let [rows @ .., trailer, error] = frames.as_slice() else {
            panic!("Unexpected frames: {frames:?}");
        };
        assert!(trailer.starts_with("\n\n") && trailer.contains("boom"));
        assert!(error.starts_with("<error:") && error.contains("boom"));
        let rows = rows.concat();
        let expected = iris.repeat(3);
        assert_eq!(rows.lines().skip(1).collect::<Vec<_>>(), expected);
    }

    #[tokio::test]
    async fn test_batches_are_written_like_a_single_serializer_would() {
        // Enough solutions for `WRITE_BUFFER_SIZE` bytes in all formats.
        let many = WRITE_BUFFER_SIZE / 16;
        let batches = [0, 3, 0, many, many, 1, 0, 2].map(example_solutions);
        let (no_batches, empty_batches) = ([], [0, 0].map(example_solutions));
        for batches in [batches.as_slice(), &no_batches, &empty_batches] {
            for format in [
                QueryResultsFormat::Json,
                QueryResultsFormat::Xml,
                QueryResultsFormat::Csv,
                QueryResultsFormat::Tsv,
            ] {
                let mut serializer = QueryResultsSerializer::from_format(format)
                    .serialize_solutions_to_writer(Vec::new(), example_variables())
                    .unwrap();
                for (iri, literal) in batches.iter().flatten() {
                    let solution = [("iri", iri), ("literal", literal)]
                        .into_iter()
                        .filter_map(|(variable, term)| {
                            let variable = VariableRef::new_unchecked(variable);
                            term.as_ref().map(|term| (variable, term))
                        });
                    serializer.serialize(solution).unwrap();
                }
                let expected = String::from_utf8(serializer.finish().unwrap()).unwrap();

                for num_tasks in 1..=3 {
                    let batches = batches.iter().map(|b| Ok(record_batch(b)));
                    let solutions = solution_stream(batches.collect::<Vec<_>>());
                    let response =
                        serialize_solutions_with_tasks(solutions, format, num_tasks)
                            .await
                            .unwrap();
                    let body = body_frames(response).await.concat();
                    assert_eq!(body, expected, "{format:?} with {num_tasks} tasks");
                }
            }
        }
    }

    #[tokio::test]
    async fn test_several_tasks_serialize_batches_at_once() {
        // The tasks that exist whenever the next batch is requested.
        let tasks = Arc::new(AtomicUsize::new(0));
        let max_tasks = Arc::clone(&tasks);
        let batches = (0..8).map(move |_| {
            let alive = Handle::current().metrics().num_alive_tasks();
            max_tasks.fetch_max(alive, Ordering::Relaxed);
            Ok(record_batch(&example_solutions(10)))
        });

        let response = serialize_solutions_with_tasks(
            solution_stream(batches),
            QueryResultsFormat::Csv,
            4,
        )
        .await
        .unwrap();

        let rows = body_frames(response).await.concat();
        assert_eq!(rows.matches("\r\n").count(), 1 + 8 * 10);
        // The task of the response requests the fourth batch while three others are serialized.
        assert_eq!(tasks.load(Ordering::Relaxed), 4);
    }

    /// An IRI and a literal, if they are bound.
    type ExampleSolution = (Option<Term>, Option<Term>);

    fn example_variables() -> Vec<Variable> {
        ["iri", "literal"].map(Variable::new_unchecked).to_vec()
    }

    fn example_solutions(len: usize) -> Vec<ExampleSolution> {
        (0..len)
            .map(|i| {
                let iri = NamedNode::new_unchecked(format!("http://example.org/{i}"));
                let literal = Literal::new_simple_literal(format!("<{i}>, \"\n"));
                (
                    (i % 2 == 0).then(|| iri.into()),
                    (i % 4 < 2).then(|| literal.into()),
                )
            })
            .collect()
    }

    fn record_batch(solutions: &[ExampleSolution]) -> RecordBatch {
        let column = |terms: Vec<&Option<Term>>| {
            let terms = terms.into_iter().map(|term| {
                term.as_ref()
                    .map(Term::as_ref)
                    .ok_or(ThinError::ExpectedError)
            });
            DefaultPlainTermEncoder
                .encode_terms(terms)
                .unwrap()
                .into_array_ref()
        };
        let columns = vec![
            column(solutions.iter().map(|(iri, _)| iri).collect()),
            column(solutions.iter().map(|(_, literal)| literal).collect()),
        ];
        RecordBatch::try_new(example_schema(), columns).unwrap()
    }

    fn example_schema() -> Arc<Schema> {
        let fields = example_variables()
            .iter()
            .map(|v| Field::new(v.as_str(), PlainTermEncoding::data_type(), true))
            .collect::<Vec<_>>();
        Arc::new(Schema::new(fields))
    }

    fn solution_stream(
        batches: impl IntoIterator<
            Item = Result<RecordBatch, DataFusionError>,
            IntoIter: Send + 'static,
        >,
    ) -> QuerySolutionStream {
        let stream =
            RecordBatchStreamAdapter::new(example_schema(), stream::iter(batches));
        QuerySolutionStream::try_new(example_variables().into(), Box::pin(stream))
            .unwrap()
    }
}
