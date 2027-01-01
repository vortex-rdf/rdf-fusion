#![cfg(test)]

use datafusion::physical_plan::displayable;
use futures::StreamExt;
use rdf_fusion::common::{GraphName, NamedNode, Quad, RdfFormat};
use rdf_fusion::execution::RdfFusionContextBuilder;
use rdf_fusion::execution::results::QueryResults;
use rdf_fusion::execution::sparql::QueryOptions;
use rdf_fusion::storage::rdf_files::RdfFileScanOptions;
use rdf_fusion::storage::vortex::VortexOpenMode;
use rdf_fusion::store::Store;
use rdf_fusion_testsuite::store_factories::vortex_store_from_quads;
use vortex_rdf_core::IndexType;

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

/// 2,000 offers of 500 products by 100 vendors from 5 countries.
fn offers() -> Vec<Quad> {
    let quad = |s: String, p: &str, o: String| {
        let node = |name: &str| NamedNode::new_unchecked(format!("http://ex/{name}"));
        Quad::new(node(&s), node(p), node(&o), GraphName::DefaultGraph)
    };
    let offers = (0..2_000).flat_map(|i| {
        [("product", i % 500), ("vendor", i % 100)]
            .map(|(p, o)| quad(format!("offer{i}"), p, format!("{p}{o}")))
    });
    let vendors = (0..100)
        .map(|i| quad(format!("vendor{i}"), "country", format!("country{}", i % 5)));
    offers.chain(vendors).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn joins_start_with_the_rarest_object_with_and_without_indexes() {
    // product7 has 4 offers, country1 has 20 vendors, but there are more offers than vendors.
    let query = "SELECT ?offer WHERE {
        ?vendor <http://ex/country> <http://ex/country1> .
        ?offer <http://ex/vendor> ?vendor ; <http://ex/product> <http://ex/product7> }";
    for mode in [VortexOpenMode::FileBacked, VortexOpenMode::InMemory] {
        for indexes in [vec![], vec![IndexType::SecondaryByCopy]] {
            let case = format!("{mode:?}, {indexes:?}");
            let builder = RdfFusionContextBuilder::new();
            let store = vortex_store_from_quads(offers(), indexes, mode, 1, builder)
                .await
                .unwrap();
            let (_, explanation) = store
                .explain_query_opt(query, QueryOptions::default())
                .await
                .unwrap();
            let plan = displayable(explanation.execution_plan.as_ref())
                .indent(true)
                .to_string();
            let scans = ["product", "vendor", "country"]
                .map(|p| plan.find(&format!("<http://ex/{p}>")).expect("a scan"));
            assert!(scans.is_sorted(), "{case}:\n{plan}");
        }
    }
}

/// Counts of one pattern over `DEFAULT_ONLY_TRIG`, and whether the scan's statistics answer
/// them without running it.
const DEFAULT_ONLY_COUNTS: [(&str, bool); 7] = [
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
    // The store counted the distinct subjects of `ex:p`, but the scan reports an estimate:
    // DataFusion's joins would pass an exact count on, as in the last query.
    (
        "SELECT (COUNT(DISTINCT ?s) AS ?c) WHERE { ?s <http://ex/p> ?o }",
        false,
    ),
    (
        "SELECT (COUNT(DISTINCT ?s) AS ?c) WHERE { ?s <http://ex/p> <http://ex/c> }",
        false,
    ),
    // The join drops one of the two subjects of `ex:p`.
    (
        "SELECT (COUNT(DISTINCT ?s) AS ?c) WHERE { ?s <http://ex/p> ?o . ?o <http://ex/q> ?x }",
        false,
    ),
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
