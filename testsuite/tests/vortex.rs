#![cfg(test)]

use datafusion::physical_plan::displayable;
use futures::StreamExt;
use rdf_fusion::common::RdfFormat;
use rdf_fusion::execution::RdfFusionContextBuilder;
use rdf_fusion::execution::results::QueryResults;
use rdf_fusion::execution::sparql::QueryOptions;
use rdf_fusion::storage::rdf_files::RdfFileScanOptions;
use rdf_fusion::storage::vortex::VortexOpenMode;
use rdf_fusion::store::Store;
use rdf_fusion_testsuite::store_factories::vortex_store_from_quads;
use vortex_rdf_core::{IndexType, TermPredicate, Verdict};

const DATA_TRIG: &str = r#"
@prefix ex: <http://ex/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
ex:a ex:p ex:b, "01"^^xsd:integer, "1"^^xsd:integer ; ex:n 3, 7 .
ex:b ex:p ex:c, "x"@en, "x"^^xsd:string .
ex:u ex:p "line1\nline2 \"q\" \\ é 中文 😀" .
<http://ex/ä> ex:p ex:a .
GRAPH ex:g1 { ex:c ex:p ex:a }
"#;

/// Only default-graph quads, so a scan of the default graph needs no graph check.
const DEFAULT_ONLY_TRIG: &str = r#"
@prefix ex: <http://ex/> .
ex:a ex:p ex:a, ex:b, ex:c .
ex:b ex:p ex:c ; ex:q ex:a .
"#;

const NO_DEFAULT_TRIG: &str = r#"
@prefix ex: <http://ex/> .
ex:a { ex:a ex:p ex:b }
ex:g2 { ex:c ex:p ex:d }
"#;

const QUERIES: [&str; 18] = [
    "ASK { ?s ?p ?o }",
    "ASK { <http://ex/nope> ?p ?o }",
    "SELECT (COUNT(*) AS ?c) WHERE { ?s ?p ?o }",
    "SELECT * WHERE { ?s ?p ?o } LIMIT 0",
    "SELECT * WHERE { ?s ?p ?o } OFFSET 1000",
    "SELECT ?s WHERE { ?s <http://ex/p> \"1\"^^<http://www.w3.org/2001/XMLSchema#integer> }",
    "SELECT ?s WHERE { ?s <http://ex/p> \"01\"^^<http://www.w3.org/2001/XMLSchema#integer> }",
    "SELECT ?s WHERE { ?s <http://ex/p> \"x\"@EN }",
    "SELECT ?s WHERE { ?s <http://ex/p> \"x\" }",
    "SELECT ?o WHERE { <http://ex/u> <http://ex/p> ?o }",
    "SELECT ?s WHERE { ?s <http://ex/n> ?n FILTER(?n > 5) }",
    "SELECT ?o WHERE { ?s <http://ex/p> ?o } ORDER BY ?o",
    "SELECT ?s ?o2 WHERE { ?s <http://ex/p> ?o . ?o <http://ex/p> ?o2 }",
    "SELECT ?g ?s WHERE { GRAPH ?g { ?s ?p ?o } }",
    // `_:s` is not `?s`: they are different columns, not an equality.
    "SELECT ?s WHERE { ?s <http://ex/p> _:s }",
    // These run on scans split into several partitions (see `stores`).
    "SELECT ?s ?o ?o2 WHERE { ?s <http://ex/p> ?o . ?o <http://ex/p> ?o2 }",
    "SELECT DISTINCT ?p WHERE { ?s ?p ?o }",
    "SELECT ?s ?o2 WHERE { ?s <http://ex/p> ?o . ?o <http://ex/p> ?o2 } ORDER BY ?s ?o2",
];

/// A `LIMIT` without `ORDER BY` may pick other rows: only the row counts must agree.
const LIMIT_QUERIES: [&str; 2] = [
    "SELECT ?s WHERE { { SELECT ?s WHERE { ?s ?p ?o } LIMIT 3 } }",
    "SELECT ?s ?o WHERE { ?s <http://ex/p> ?o } LIMIT 4",
];

/// Builds a vortex store, opened with `mode`, and a memory store over the same quads.
async fn stores(trig: &str, partitions: usize, mode: VortexOpenMode) -> (Store, Store) {
    let memory: Store = RdfFusionContextBuilder::new()
        .in_memory()
        .with_single_partition_session_config()
        .try_into()
        .unwrap();
    memory
        .load_from_reader(
            std::io::Cursor::new(trig.as_bytes().to_vec()),
            RdfFileScanOptions::with_format(RdfFormat::TriG),
        )
        .await
        .unwrap();
    let quads = memory
        .quads_for_pattern(None, None, None, None)
        .await
        .unwrap()
        .try_collect_to_vec()
        .await
        .unwrap();
    let vortex = vortex_store_from_quads(
        quads,
        vec![IndexType::SecondaryByCopy],
        mode,
        partitions,
        RdfFusionContextBuilder::new(),
    )
    .await
    .unwrap();
    (vortex, memory)
}

/// Solutions spelled `?v=term`, sorted unless the query has an `ORDER BY`.
async fn answers(store: &Store, query: &str) -> Vec<String> {
    match store.query(query).await.unwrap() {
        QueryResults::Boolean(b) => vec![b.to_string()],
        QueryResults::Solutions(mut solutions) => {
            let mut rows = Vec::new();
            while let Some(solution) = solutions.next().await {
                let solution = solution.unwrap();
                rows.push(
                    solution
                        .iter()
                        .map(|(v, t)| format!("?{}={t}", v.as_str()))
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
            if !query.contains("ORDER BY") {
                rows.sort();
            }
            rows
        }
        QueryResults::Graph(_) => unreachable!("only SELECT and ASK are used"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vortex_answers_match_memory() {
    for partitions in [1, 4] {
        let (vortex, memory) =
            stores(DATA_TRIG, partitions, VortexOpenMode::FileBacked).await;
        for q in QUERIES {
            let (mut actual, mut expected) =
                (answers(&vortex, q).await, answers(&memory, q).await);
            if q.contains("ORDER BY") {
                // "01" and "1" (xsd:integer) tie under ORDER BY, so their relative order is
                // unspecified. The sequence must agree once the tie is normalised, and the
                // exact rows must agree as a multiset.
                let normalize = |rows: &[String]| {
                    rows.iter()
                        .map(|r| r.replace("\"01\"^^", "\"1\"^^"))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    normalize(&actual),
                    normalize(&expected),
                    "{q} ({partitions} partitions)"
                );
                actual.sort();
                expected.sort();
            }
            assert_eq!(actual, expected, "{q} ({partitions} partitions)");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vortex_limits_match_memory_row_counts() {
    for partitions in [1, 4] {
        let (vortex, memory) =
            stores(DATA_TRIG, partitions, VortexOpenMode::FileBacked).await;
        for q in LIMIT_QUERIES {
            let (actual, expected) =
                (answers(&vortex, q).await, answers(&memory, q).await);
            assert!(!expected.is_empty(), "{q}");
            assert_eq!(
                actual.len(),
                expected.len(),
                "{q} ({partitions} partitions)"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graphs_without_a_default_graph() {
    let (vortex, memory) = stores(NO_DEFAULT_TRIG, 1, VortexOpenMode::FileBacked).await;
    let q = "SELECT ?g ?s WHERE { GRAPH ?g { ?s ?p ?o } }";
    let expected = answers(&memory, q).await;
    assert!(!expected.is_empty());
    assert_eq!(answers(&vortex, q).await, expected);
}

/// Counts of one pattern over `DEFAULT_ONLY_TRIG`, and whether the scan's statistics answer
/// them without running it.
const DEFAULT_ONLY_COUNTS: [(&str, bool); 4] = [
    ("SELECT (COUNT(*) AS ?c) WHERE { ?s ?p ?o }", true),
    (
        "SELECT (COUNT(*) AS ?c) WHERE { ?s <http://ex/p> ?o }",
        true,
    ),
    (
        "SELECT (COUNT(?o) AS ?c) WHERE { ?s <http://ex/p> ?o }",
        true,
    ),
    // The repeated variable is checked on the codes read.
    ("SELECT (COUNT(*) AS ?c) WHERE { ?s ?p ?s }", false),
];

/// Counts over `DATA_TRIG`, as `DEFAULT_ONLY_COUNTS`.
const DATA_COUNTS: [(&str, bool); 1] = [
    // The named graphs are kept when the scan first runs.
    (
        "SELECT (COUNT(*) AS ?c) WHERE { GRAPH ?g { ?s ?p ?o } }",
        false,
    ),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn counts_come_from_the_statistics_of_whole_views() {
    for mode in [VortexOpenMode::FileBacked, VortexOpenMode::InMemory] {
        for partitions in [1, 4] {
            for (trig, counts) in [
                (DEFAULT_ONLY_TRIG, &DEFAULT_ONLY_COUNTS[..]),
                (DATA_TRIG, &DATA_COUNTS[..]),
            ] {
                let (vortex, memory) = stores(trig, partitions, mode).await;
                for &(query, from_statistics) in counts {
                    let case = format!("{query} ({mode:?}, {partitions} partitions)");
                    assert_eq!(
                        answers(&vortex, query).await,
                        answers(&memory, query).await,
                        "{case}"
                    );
                    let (_, explanation) = vortex
                        .explain_query_opt(query, QueryOptions::default())
                        .await
                        .unwrap();
                    let plan = displayable(explanation.execution_plan.as_ref())
                        .indent(true)
                        .to_string();
                    assert_eq!(
                        !plan.contains("VortexQuadScanExec"),
                        from_statistics,
                        "{case}:\n{plan}"
                    );
                }
            }
        }
    }
}

/// Terms of every kind that a FILTER may see.
const FILTER_TERMS: [&str; 31] = [
    "<http://ex/5>",
    "_:b5",
    "\"\"",
    "\"5\"",
    "\"abc\"",
    "\"bcd\"",
    "\"5\"@en",
    "\"abc\"@en",
    "\"abc\"@en-us",
    "\"abc\"@de",
    "\"5\"^^<http://ex/type>",
    "\"5\"^^<http://www.w3.org/2001/XMLSchema#integer>",
    "\"05\"^^<http://www.w3.org/2001/XMLSchema#integer>",
    "\"-7\"^^<http://www.w3.org/2001/XMLSchema#int>",
    "\"5.0\"^^<http://www.w3.org/2001/XMLSchema#decimal>",
    "\"5.5\"^^<http://www.w3.org/2001/XMLSchema#decimal>",
    "\"5e0\"^^<http://www.w3.org/2001/XMLSchema#double>",
    "\"0.1\"^^<http://www.w3.org/2001/XMLSchema#float>",
    "\"NaN\"^^<http://www.w3.org/2001/XMLSchema#double>",
    "\"true\"^^<http://www.w3.org/2001/XMLSchema#boolean>",
    "\"2025-12-25\"^^<http://www.w3.org/2001/XMLSchema#date>",
    "\"2025-12-25T10:00:00Z\"^^<http://www.w3.org/2001/XMLSchema#dateTime>",
    "\"P1D\"^^<http://www.w3.org/2001/XMLSchema#duration>",
    // The lexical forms of these are not valid for their datatypes.
    "\"abc\"^^<http://www.w3.org/2001/XMLSchema#integer>",
    "\"5.5\"^^<http://www.w3.org/2001/XMLSchema#int>",
    "\"\"^^<http://www.w3.org/2001/XMLSchema#decimal>",
    "\"abc\"^^<http://www.w3.org/2001/XMLSchema#double>",
    "\"abc\"^^<http://www.w3.org/2001/XMLSchema#boolean>",
    "\"2025-13-01\"^^<http://www.w3.org/2001/XMLSchema#date>",
    "\"2025-12-25\"^^<http://www.w3.org/2001/XMLSchema#dateTime>",
    "\"abc\"^^<http://www.w3.org/2001/XMLSchema#duration>",
];

/// The kind and the argument of a [`TermPredicate`], and the same condition in SPARQL.
const FILTERS: [(&str, &str, &str); 25] = [
    ("is_literal", "", "isLiteral(?o)"),
    ("is_iri", "", "isIRI(?o)"),
    ("is_blank", "", "isBlank(?o)"),
    (
        "datatype",
        "http://www.w3.org/2001/XMLSchema#integer",
        "DATATYPE(?o) = xsd:integer",
    ),
    (
        "datatype",
        "http://www.w3.org/2001/XMLSchema#string",
        "DATATYPE(?o) = xsd:string",
    ),
    ("lang", "en", "LANG(?o) = \"en\""),
    ("lang", "", "LANG(?o) = \"\""),
    ("lang_matches", "en", "LANGMATCHES(LANG(?o), \"en\")"),
    ("lang_matches", "*", "LANGMATCHES(LANG(?o), \"*\")"),
    ("num_eq", "5", "?o = 5"),
    ("num_ne", "5", "?o != 5"),
    ("num_ne", "5", "5 != ?o"),
    ("num_ne", "5", "?o NOT IN (5)"),
    ("num_lt", "5", "?o < 5"),
    ("num_le", "5", "?o <= 5"),
    ("num_gt", "5.0", "?o > 5.0"),
    ("num_ge", "5e0", "?o >= 5e0"),
    ("contains", "\"b\"", "CONTAINS(?o, \"b\")"),
    ("contains", "\"b\"@en", "CONTAINS(?o, \"b\"@en)"),
    ("strstarts", "\"a\"", "STRSTARTS(?o, \"a\")"),
    ("strstarts", "\"a\"@en", "STRSTARTS(?o, \"a\"@en)"),
    ("strends", "\"c\"", "STRENDS(?o, \"c\")"),
    ("strends", "\"c\"@en", "STRENDS(?o, \"c\"@en)"),
    ("regex", "^ab", "REGEX(?o, \"^ab\")"),
    ("regex", "5", "REGEX(?o, \"5\")"),
];

/// Before the store can decide a FILTER by itself, both must agree on every term that
/// [`TermPredicate`] decides.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filters_agree_with_the_predicates_of_vortex_rdf() {
    let data = FILTER_TERMS
        .iter()
        .enumerate()
        .map(|(i, term)| format!("<http://ex/s{i}> <http://ex/p> {term} .\n"))
        .collect::<String>();
    let (vortex, _) = stores(&data, 1, VortexOpenMode::FileBacked).await;

    let mut disagreements = Vec::new();
    for (kind, arg, filter) in FILTERS {
        let kept = answers(
            &vortex,
            &format!(
                "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
                SELECT ?s {{ ?s <http://ex/p> ?o FILTER({filter}) }}"
            ),
        )
        .await;
        let predicate = TermPredicate::parse(kind, arg).unwrap();
        for (i, term) in FILTER_TERMS.iter().enumerate() {
            let is_kept = kept.contains(&format!("?s=<http://ex/s{i}>"));
            match predicate.eval(term) {
                Verdict::True if !is_kept => {
                    disagreements.push(format!("{filter} drops {term}"));
                }
                Verdict::False if is_kept => {
                    disagreements.push(format!("{filter} keeps {term}"));
                }
                Verdict::True | Verdict::False | Verdict::Unknown => {}
            }
        }
    }
    assert!(disagreements.is_empty(), "{disagreements:#?}");
}
