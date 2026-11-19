//! The shared test fixture: a small Dictionary store, resident or file-mapped.

use crate::VortexObjectIdDictionary;
use futures::stream;
use oxrdfio::{RdfFormat, RdfParser};
use rdf_fusion_common::{
    ActiveGraph, BlankNodeMatchingMode, NamedNode, NamedNodePattern, QuadPattern, Term,
    TermPattern, TriplePattern, Variable,
};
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
    #[allow(dead_code)] // read by the scan tests of later tasks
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
