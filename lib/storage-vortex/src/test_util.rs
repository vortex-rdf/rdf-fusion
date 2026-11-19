//! The shared test fixture: a small Dictionary store, resident or file-mapped.

use crate::VortexObjectIdDictionary;
use crate::pattern::{Resolution, resolve_pattern};
use crate::scan::{ScanOptions, VortexQuadScanExec};
use datafusion::arrow::array::{AsArray, RecordBatch};
use datafusion::arrow::datatypes::{Int64Type, SchemaRef};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::{ExecutionPlan, collect_partitioned};
use futures::stream;
use oxrdfio::{RdfFormat, RdfParser};
use rdf_fusion_common::{
    ActiveGraph, BlankNodeMatchingMode, NamedNode, NamedNodePattern, QuadPattern, Term,
    TermPattern, TriplePattern, Variable,
};
use rdf_fusion_encoding::QuadStorageEncoding;
use rdf_fusion_encoding::object_id::{ObjectIdDictionary, ObjectIdEncoding};
use rdf_fusion_logical::quad_pattern::compute_quad_pattern_schema;
use std::str::FromStr;
use std::sync::Arc;
use vortex_rdf_core::{
    Indexes, LayoutStrategy, RawQuad, TermCode, VortexRdfError, VortexRdfStore,
};

pub(crate) const FIXTURE_NQUADS: &str = "\
<http://ex/a> <http://ex/p> <http://ex/b> .
<http://ex/a> <http://ex/p> \"01\"^^<http://www.w3.org/2001/XMLSchema#integer> .
<http://ex/a> <http://ex/q> <http://ex/a> .
_:b1 <http://ex/p> <http://ex/c> .
<http://ex/c> <http://ex/p> <http://ex/a> <http://ex/g1> .
<http://ex/d> <http://ex/p> \"x\"@en <http://ex/g2> .
";

#[derive(Clone, Copy, Debug)]
pub(crate) enum FixtureStore {
    Resident,
    Mapped,
}

pub(crate) const FIXTURE_STORES: [FixtureStore; 2] =
    [FixtureStore::Resident, FixtureStore::Mapped];

pub(crate) struct Fixture {
    pub store: VortexRdfStore,
    pub dictionary: Arc<VortexObjectIdDictionary>,
    _dir: Option<tempfile::TempDir>,
}

impl Fixture {
    /// Builds a Dictionary store from N-Quads, resident or written to a file and
    /// mapped back.
    pub async fn from_nquads(nquads: &str, kind: FixtureStore, indexes: Indexes) -> Self {
        let quads: Vec<Result<RawQuad, VortexRdfError>> =
            RdfParser::from_format(RdfFormat::NQuads)
                .for_slice(nquads.as_bytes())
                .map(|quad| Ok(RawQuad::from_quad(&quad.expect("valid N-Quads"))))
                .collect();
        let built = VortexRdfStore::from_quads(
            stream::iter(quads),
            LayoutStrategy::Dictionary,
            indexes,
        )
        .await
        .expect("store builds");

        let (store, dir) = match kind {
            FixtureStore::Resident => (built, None),
            FixtureStore::Mapped => {
                let dir = tempfile::tempdir().expect("temp dir");
                let path = dir.path().join("store.vortex");
                let bytes = built.to_bytes().await.expect("store serializes");
                tokio::fs::write(&path, bytes)
                    .await
                    .expect("store is written");
                let store = VortexRdfStore::from_file(&path).await.expect("store opens");
                (store, Some(dir))
            }
        };
        let reader = store
            .dict_reader()
            .expect("Dictionary store has a dictionary");
        let dictionary = Arc::new(
            VortexObjectIdDictionary::new(reader)
                .await
                .expect("dictionary opens"),
        );
        Self {
            store,
            dictionary,
            _dir: dir,
        }
    }

    pub async fn new(kind: FixtureStore) -> Self {
        Self::from_nquads(FIXTURE_NQUADS, kind, vec![]).await
    }

    /// The code of a term given in its N-Triples spelling; panics when absent.
    pub async fn code(&self, spelling: &str) -> TermCode {
        let term = Term::from_str(spelling).expect("valid term spelling");
        self.dictionary
            .encode_term(term.as_ref())
            .await
            .expect("encode works")
            .unwrap_or_else(|| panic!("{spelling} is not in the fixture"))
    }

    /// Builds the plan for `pattern`, as the storage snapshot does: the pattern's schema in the
    /// ObjectId encoding over `self.dictionary`, projected by `projection`; an `EmptyExec` when
    /// the pattern cannot match, else a scan of `store.match_pattern(..)` in batches of 2 rows.
    pub async fn scan(
        &self,
        pattern: &QuadPattern,
        projection: Option<Vec<usize>>,
    ) -> Arc<dyn ExecutionPlan> {
        let encoding = QuadStorageEncoding::ObjectId(Arc::new(ObjectIdEncoding::new(
            Arc::clone(&self.dictionary) as Arc<dyn ObjectIdDictionary>,
        )));
        let schema = compute_quad_pattern_schema(pattern, &encoding);
        let schema: SchemaRef = match &projection {
            None => Arc::clone(schema.inner()),
            Some(projection) => Arc::new(
                schema
                    .as_arrow()
                    .project(projection)
                    .expect("valid projection"),
            ),
        };
        let resolution =
            resolve_pattern(pattern, projection.as_deref(), &self.dictionary)
                .await
                .expect("pattern resolves");
        let resolved = match resolution {
            Resolution::Empty => return Arc::new(EmptyExec::new(schema)),
            Resolution::Resolved(resolved) => resolved,
        };
        let view = self
            .store
            .match_pattern(
                resolved.subject.as_ref(),
                resolved.predicate.as_ref(),
                resolved.object.as_ref(),
                resolved.graph.as_ref(),
            )
            .await
            .expect("pattern matches");
        Arc::new(
            VortexQuadScanExec::try_new(
                pattern.clone(),
                view,
                resolved,
                schema,
                self.dictionary.default_graph_code(),
                ScanOptions { batch_size: 2 },
            )
            .expect("scan builds"),
        )
    }

    /// Executes every partition of `plan` and spells its rows: each id decoded to its term's
    /// N-Triples spelling, `None` for NULL. The rows are sorted.
    pub async fn rows(&self, plan: Arc<dyn ExecutionPlan>) -> Vec<Vec<Option<String>>> {
        let mut rows = Vec::new();
        for batch in execute(plan).await {
            let mut columns: Vec<Vec<Option<String>>> = Vec::new();
            for column in batch.columns() {
                let ids = column.as_primitive::<Int64Type>();
                let codes: Vec<TermCode> =
                    ids.iter().flatten().map(|id| id as TermCode).collect();
                let mut terms = self
                    .dictionary
                    .decode_terms(&codes)
                    .await
                    .expect("ids decode")
                    .into_iter();
                columns.push(
                    ids.iter()
                        .map(|id| {
                            id.map(|_| terms.next().expect("one term per id").to_string())
                        })
                        .collect(),
                );
            }
            for row in 0..batch.num_rows() {
                rows.push(columns.iter().map(|column| column[row].clone()).collect());
            }
        }
        rows.sort();
        rows
    }

    /// Executes every partition of `plan` and counts its rows.
    pub async fn row_count(&self, plan: Arc<dyn ExecutionPlan>) -> usize {
        execute(plan).await.iter().map(RecordBatch::num_rows).sum()
    }
}

/// The batches of every partition of `plan`.
async fn execute(plan: Arc<dyn ExecutionPlan>) -> Vec<RecordBatch> {
    collect_partitioned(plan, Arc::new(TaskContext::default()))
        .await
        .expect("plan executes")
        .into_iter()
        .flatten()
        .collect()
}

/// "?x" becomes a variable; anything else goes through `Term::from_str` (the predicate must be
/// a variable or an IRI).
pub(crate) fn quad_pattern(
    active_graph: ActiveGraph,
    graph_variable: Option<&str>,
    s: &str,
    p: &str,
    o: &str,
    mode: BlankNodeMatchingMode,
) -> QuadPattern {
    fn term(spelling: &str) -> TermPattern {
        match spelling.strip_prefix('?') {
            Some(name) => TermPattern::Variable(Variable::new_unchecked(name)),
            None => match Term::from_str(spelling).expect("valid term spelling") {
                Term::NamedNode(node) => TermPattern::NamedNode(node),
                Term::BlankNode(node) => TermPattern::BlankNode(node),
                Term::Literal(literal) => TermPattern::Literal(literal),
            },
        }
    }
    let predicate = match p.strip_prefix('?') {
        Some(name) => NamedNodePattern::Variable(Variable::new_unchecked(name)),
        None => NamedNodePattern::NamedNode(
            NamedNode::from_str(p).expect("predicate is an IRI"),
        ),
    };
    QuadPattern::new(
        active_graph,
        graph_variable.map(Variable::new_unchecked),
        TriplePattern {
            subject: term(s),
            predicate,
            object: term(o),
        },
        mode,
    )
}
