//! The tests of the scan leaf.

use super::VortexQuadScanExec;
use crate::test_util::{
    FIXTURE_NQUADS, FIXTURE_STORES, Fixture, FixtureStore, generated_nquads, quad_pattern,
};
use datafusion::arrow::array::{Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::stats::Precision;
use datafusion::config::ConfigOptions;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, DynamicFilterPhysicalExpr, in_list, lit,
};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter_pushdown::{
    ChildFilterPushdownResult, ChildPushdownResult, FilterPushdownPhase, PushedDown,
};
use datafusion::physical_plan::{
    ExecutionPlan, StatisticsArgs, StatisticsContext, collect, displayable,
};
use rdf_fusion_common::{
    ActiveGraph, BlankNodeMatchingMode, GraphName, Literal, NamedNode, QuadPattern,
};
use rdf_fusion_extensions::storage::{ObjectComparison, ObjectCondition, QuadStorage};
use std::num::NonZeroUsize;
use std::str::FromStr;
use std::sync::Arc;
use vortex_rdf_core::IndexType;

const A: &str = "<http://ex/a>";
const B: &str = "<http://ex/b>";
const C: &str = "<http://ex/c>";
const D: &str = "<http://ex/d>";
const P: &str = "<http://ex/p>";
const Q: &str = "<http://ex/q>";
const G1: &str = "<http://ex/g1>";
const G2: &str = "<http://ex/g2>";
const B1: &str = "_:b1";
const INT_01: &str = "\"01\"^^<http://www.w3.org/2001/XMLSchema#integer>";
const INT_1: &str = "\"1\"^^<http://www.w3.org/2001/XMLSchema#integer>";
const X_EN: &str = "\"x\"@en";

/// The pattern `s p o` over `active_graph` ("?x" is a variable).
fn pattern(
    active_graph: ActiveGraph,
    graph_variable: Option<&str>,
    s: &str,
    p: &str,
    o: &str,
) -> QuadPattern {
    quad_pattern(
        active_graph,
        graph_variable,
        s,
        p,
        o,
        BlankNodeMatchingMode::Variable,
    )
}

/// The pattern `s p o` over the default graph.
fn default_graph(s: &str, p: &str, o: &str) -> QuadPattern {
    pattern(ActiveGraph::DefaultGraph, None, s, p, o)
}

/// Rows of spellings, as `Fixture::rows` returns them: sorted.
fn spelled(rows: &[&[&str]]) -> Vec<Vec<Option<String>>> {
    let mut rows: Vec<Vec<Option<String>>> = rows
        .iter()
        .map(|row| row.iter().map(|term| Some((*term).to_owned())).collect())
        .collect();
    rows.sort();
    rows
}

async fn rows_of(fixture: &Fixture, pattern: &QuadPattern) -> Vec<Vec<Option<String>>> {
    fixture.rows(fixture.scan(pattern, None).await).await
}

fn num_rows(plan: &Arc<dyn ExecutionPlan>) -> Precision<usize> {
    partition_num_rows(plan, None)
}

fn partition_num_rows(
    plan: &Arc<dyn ExecutionPlan>,
    partition: Option<usize>,
) -> Precision<usize> {
    StatisticsContext::new()
        .compute(
            plan.as_ref(),
            &StatisticsArgs::new().with_partition(partition),
        )
        .expect("statistics")
        .num_rows
}

/// 10,000 default-graph quads over three predicates (see `generated_nquads`), with the
/// secondary indexes, file-backed.
async fn generated() -> Fixture {
    Fixture::from_nquads(
        &generated_nquads(10_000),
        FixtureStore::FileBacked,
        vec![IndexType::SecondaryByCopy],
    )
    .await
}

/// The spelling of `<http://ex/{name}>`.
fn ex(name: &str) -> Option<String> {
    Some(format!("<http://ex/{name}>"))
}

fn scan_of(plan: &Arc<dyn ExecutionPlan>) -> &VortexQuadScanExec {
    plan.downcast_ref::<VortexQuadScanExec>()
        .expect("a vortex quad scan")
}

/// The scan `plan`, cut into `partitions` partitions.
fn partitioned(
    plan: &Arc<dyn ExecutionPlan>,
    partitions: usize,
) -> Arc<dyn ExecutionPlan> {
    let partitions = NonZeroUsize::new(partitions).expect("at least one partition");
    Arc::new(scan_of(plan).with_partitions(partitions))
}

/// A dynamic filter over `columns` whose current value is `expr`.
fn dynamic(
    columns: Vec<Arc<dyn PhysicalExpr>>,
    expr: Arc<dyn PhysicalExpr>,
) -> Arc<dyn PhysicalExpr> {
    let filter = DynamicFilterPhysicalExpr::new(columns, lit(true));
    filter.update(expr).expect("the filter updates");
    Arc::new(filter)
}

/// `plan` after a parent pushed `filters` into it, as the filter pushdown rule does.
fn pushed(
    plan: &Arc<dyn ExecutionPlan>,
    filters: Vec<Arc<dyn PhysicalExpr>>,
) -> Arc<dyn ExecutionPlan> {
    let result = ChildPushdownResult {
        parent_filters: filters
            .into_iter()
            .map(|filter| ChildFilterPushdownResult {
                filter,
                child_results: vec![],
            })
            .collect(),
        self_filters: vec![],
    };
    let propagation = plan
        .handle_child_pushdown_result(
            FilterPushdownPhase::Post,
            result,
            &ConfigOptions::default(),
        )
        .expect("the filters push down");
    assert!(
        propagation
            .filters
            .iter()
            .all(|filter| matches!(filter, PushedDown::No)),
        "the scan never evaluates the filters itself"
    );
    propagation
        .updated_node
        .expect("the scan takes the dynamic filters")
}

fn metric(plan: &Arc<dyn ExecutionPlan>, name: &str) -> Option<usize> {
    plan.metrics()
        .expect("metrics")
        .sum_by_name(name)
        .map(|value| value.as_usize())
}

#[tokio::test]
async fn scans_constants_in_each_position() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        assert_eq!(
            rows_of(&fixture, &default_graph("?s", P, "?o")).await,
            spelled(&[&[A, B], &[A, INT_01], &[B1, C]]),
            "{kind:?}"
        );
        assert_eq!(
            rows_of(&fixture, &default_graph(A, "?p", "?o")).await,
            spelled(&[&[P, B], &[P, INT_01], &[Q, A]]),
            "{kind:?}"
        );
        assert_eq!(
            rows_of(&fixture, &default_graph("?s", "?p", A)).await,
            spelled(&[&[A, Q]]),
            "{kind:?}"
        );
    }
}

#[tokio::test]
async fn lexical_forms_match_exactly() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        assert_eq!(
            rows_of(&fixture, &default_graph("?s", P, INT_1)).await,
            spelled(&[]),
            "{kind:?}"
        );
        assert_eq!(
            rows_of(&fixture, &default_graph("?s", P, INT_01)).await,
            spelled(&[&[A]]),
            "{kind:?}"
        );
    }
}

#[tokio::test]
async fn repeated_variables_filter_rows() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        let pattern = default_graph("?x", "?p", "?x");
        let plan = fixture.scan(&pattern, None).await;
        assert_eq!(
            fixture.rows(Arc::clone(&plan)).await,
            spelled(&[&[A, Q]]),
            "{kind:?}"
        );
        // The residual check runs after the read: all four default-graph rows are read.
        let metrics = plan.metrics().expect("metrics");
        let rows_read = metrics.sum_by_name("rows_read").map(|v| v.as_usize());
        assert_eq!(rows_read, Some(4), "{kind:?}");
        assert_eq!(metrics.output_rows(), Some(1), "{kind:?}");
        // Without columns, the check still drops rows.
        let count = fixture.scan(&pattern, Some(vec![])).await;
        assert_eq!(fixture.row_count(count).await, 1, "{kind:?}");
    }
}

#[tokio::test]
async fn named_graphs_and_unions() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        let named = pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o");
        assert_eq!(
            rows_of(&fixture, &named).await,
            spelled(&[&[G1, C, P, A], &[G2, D, P, X_EN]]),
            "{kind:?}"
        );
        let g1 = GraphName::NamedNode(NamedNode::new_unchecked("http://ex/g1"));
        let union = ActiveGraph::Union(vec![g1, GraphName::DefaultGraph]);
        assert_eq!(
            rows_of(&fixture, &pattern(union, None, "?s", P, "?o")).await,
            spelled(&[&[A, B], &[A, INT_01], &[B1, C], &[C, A]]),
            "{kind:?}"
        );
    }
}

#[tokio::test]
async fn without_a_default_graph_code_zero_is_a_graph() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::from_nquads(
            "<http://ex/a> <http://ex/p> <http://ex/b> <http://ex/a> .\n",
            kind,
            vec![],
        )
        .await;
        assert_eq!(fixture.dictionary.default_graph_code(), None, "{kind:?}");
        assert_eq!(fixture.code(A).await, 0, "{kind:?}");
        let named = pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o");
        assert_eq!(
            rows_of(&fixture, &named).await,
            spelled(&[&[A, A, P, B]]),
            "{kind:?}"
        );
    }
}

/// For `GRAPH ?g { ?s ?p ?o }` over `active_graph`: how many batches carry a null mask on
/// the graph column, and how many graph ids are NULL.
async fn graph_nulls(fixture: &Fixture, active_graph: ActiveGraph) -> (usize, usize) {
    let plan = fixture
        .scan(&pattern(active_graph, Some("g"), "?s", "?p", "?o"), None)
        .await;
    let batches = collect(plan, Arc::new(TaskContext::default()))
        .await
        .expect("the scan runs");
    let graphs = || batches.iter().map(|batch| batch.column(0));
    (
        graphs().filter(|ids| ids.nulls().is_some()).count(),
        graphs().map(|ids| ids.null_count()).sum(),
    )
}

#[tokio::test]
async fn graph_ids_get_a_null_mask_only_where_the_default_graph_can_match() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        // `GRAPH ?g` ranges over the named graphs only: no row can be the default graph.
        assert_eq!(
            graph_nulls(&fixture, ActiveGraph::AnyNamedGraph).await,
            (0, 0),
            "{kind:?}"
        );
        // Over all graphs, or a union that holds the default graph, its four quads still
        // come out NULL.
        let g1 = GraphName::NamedNode(NamedNode::new_unchecked("http://ex/g1"));
        let union = ActiveGraph::Union(vec![g1, GraphName::DefaultGraph]);
        for active_graph in [ActiveGraph::AllGraphs, union] {
            let (masks, nulls) = graph_nulls(&fixture, active_graph).await;
            assert!(masks > 0, "{kind:?}");
            assert_eq!(nulls, 4, "{kind:?}");
        }
    }
}

#[tokio::test]
async fn empty_projection_counts_rows() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        let plan = fixture
            .scan(&default_graph("?s", "?p", "?o"), Some(vec![]))
            .await;
        assert!(plan.schema().fields().is_empty(), "{kind:?}");
        assert_eq!(fixture.row_count(plan).await, 4, "{kind:?}");
    }
}

#[tokio::test]
async fn a_scan_of_its_whole_view_counts_exactly() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        let rows = num_rows(&fixture.scan(&default_graph("?s", P, "?o"), None).await);
        match kind {
            FixtureStore::Resident => assert_eq!(rows, Precision::Exact(3)),
            // A file-backed view may only know a bound: its filter is still to be run.
            FixtureStore::FileBacked => assert!(
                matches!(rows, Precision::Inexact(n) if (3..=6).contains(&n)),
                "{rows:?}"
            ),
        }
        let empty = num_rows(&fixture.scan(&default_graph(B, "?p", "?o"), None).await);
        assert_eq!(empty, Precision::Exact(0), "{kind:?}");
    }
}

#[tokio::test]
async fn rows_dropped_from_the_view_make_the_count_a_bound() {
    for kind in FIXTURE_STORES {
        let generated = Fixture::from_nquads(
            &generated_nquads(10_000),
            kind,
            vec![IndexType::SecondaryByCopy],
        )
        .await;
        let p0 = generated
            .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
            .await;
        assert_eq!(num_rows(&p0), Precision::Exact(3_334), "{kind:?}");
        // The dynamic filters narrow the view at the first poll.
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let code = generated.code("<http://ex/s3>").await as i64;
        let narrowed = pushed(
            &p0,
            vec![dynamic(
                vec![Arc::clone(&subject)],
                between(&subject, code, code),
            )],
        );
        assert_eq!(num_rows(&narrowed), Precision::Inexact(3_334), "{kind:?}");
        // The repeated variable is checked on the codes read.
        let repeated = generated.scan(&default_graph("?x", "?p", "?x"), None).await;
        assert_eq!(
            scan_of(&repeated).view_statistics.rows.exact,
            Some(10_000),
            "{kind:?}"
        );
        assert_eq!(num_rows(&repeated), Precision::Inexact(10_000), "{kind:?}");
        // The named graphs are kept at the first poll.
        let fixture = Fixture::new(kind).await;
        let named = fixture
            .scan(
                &pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o"),
                None,
            )
            .await;
        assert_eq!(
            scan_of(&named).view_statistics.rows.exact,
            Some(6),
            "{kind:?}"
        );
        assert_eq!(num_rows(&named), Precision::Inexact(6), "{kind:?}");
    }
}

#[tokio::test]
async fn an_object_searched_for_gets_its_share_of_the_predicates_rows() {
    // 10,000 quads for each of 2 predicates and 3 objects.
    let nquads: String = (0..60_000)
        .map(|i| {
            format!(
                "<http://ex/s{i}> <http://ex/p{}> <http://ex/o{}> .\n",
                i % 2,
                i % 3
            )
        })
        .collect();
    let pattern = default_graph("?s", "<http://ex/p0>", "<http://ex/o0>");
    for kind in FIXTURE_STORES {
        for (indexes, rows, shown) in [
            // Nothing tells which of p0's 30,000 quads have o0, one of its 3 objects.
            (vec![], Precision::Inexact(10_000), "rows=10000 (estimated)"),
            // The index finds o0's 20,000 quads, and their predicates are still to be checked.
            (
                vec![IndexType::SecondaryByReference],
                Precision::Inexact(20_000),
                "rows=20000 (bound)",
            ),
            (
                vec![IndexType::SecondaryByCopy],
                Precision::Exact(10_000),
                "rows=10000 (exact)",
            ),
        ] {
            let case = format!("{kind:?}, {indexes:?}");
            let store = Fixture::from_nquads(&nquads, kind, indexes).await;
            let plan = store.scan(&pattern, None).await;
            assert_eq!(num_rows(&plan), rows, "{case}");
            // p0 has 30,000 subjects, but a scan has no more of them than rows.
            assert_eq!(distinct_counts(&plan), [rows.to_inexact()], "{case}");
            let line = displayable(plan.as_ref()).one_line().to_string();
            assert!(line.contains(shown), "{case}: {line}");
        }
    }
}

#[tokio::test]
async fn a_repeated_variable_gets_its_share_of_the_rows() {
    // 100 subjects with 100 objects each: one of these is the subject itself.
    let nquads: String = (0..10_000)
        .map(|i| {
            let (subject, object) = (i / 100, i % 100);
            format!("<http://ex/n{subject}> <http://ex/p> <http://ex/n{object}> .\n")
        })
        .collect();
    for kind in FIXTURE_STORES {
        let store = Fixture::from_nquads(&nquads, kind, vec![]).await;
        let loops = store
            .scan(&default_graph("?x", "<http://ex/p>", "?x"), None)
            .await;
        assert_eq!(num_rows(&loops), Precision::Inexact(100), "{kind:?}");
        assert_eq!(
            distinct_counts(&loops),
            [Precision::Inexact(100)],
            "{kind:?}"
        );
        let line = displayable(loops.as_ref()).one_line().to_string();
        assert!(line.contains("rows=100 (estimated)"), "{kind:?}: {line}");
    }
}

/// The distinct counts the scan `plan` reports, one per output column.
fn distinct_counts(plan: &Arc<dyn ExecutionPlan>) -> Vec<Precision<usize>> {
    StatisticsContext::new()
        .compute(plan.as_ref(), &StatisticsArgs::new())
        .expect("statistics")
        .column_statistics
        .iter()
        .map(|column| column.distinct_count)
        .collect()
}

#[tokio::test]
async fn a_bound_predicate_reports_its_distinct_subjects_and_objects() {
    for kind in FIXTURE_STORES {
        let generated = Fixture::from_nquads(
            &generated_nquads(10_000),
            kind,
            vec![IndexType::SecondaryByCopy],
        )
        .await;
        // p0's 3,334 quads have as many subjects and 100 objects.
        let p0 = generated
            .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
            .await;
        assert_eq!(
            distinct_counts(&p0),
            [Precision::Inexact(3_334), Precision::Inexact(100)],
            "{kind:?}"
        );
        // 34 of them have the object o3: at most as many subjects.
        let o3 = generated
            .scan(
                &default_graph("?s", "<http://ex/p0>", "<http://ex/o3>"),
                None,
            )
            .await;
        assert_eq!(distinct_counts(&o3), [Precision::Inexact(34)], "{kind:?}");
        // Without a bound predicate, nothing is known.
        let all = generated.scan(&default_graph("?s", "?p", "?o"), None).await;
        assert_eq!(distinct_counts(&all), [Precision::Absent; 3], "{kind:?}");
    }
}

#[tokio::test]
async fn explain_shows_the_access_path_and_the_pushdowns() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        let plan = fixture.scan(&default_graph(A, "?p", "?o"), None).await;
        let line = displayable(plan.as_ref()).one_line().to_string();
        assert!(line.starts_with("VortexQuadScanExec: "), "{kind:?}: {line}");
        assert!(line.contains("served=base"), "{kind:?}: {line}");

        let plan = partitioned(&plan, 4)
            .with_fetch(Some(10))
            .expect("the scan takes a fetch");
        let predicate: Arc<dyn PhysicalExpr> = Arc::new(Column::new("p", 0));
        let plan = pushed(&plan, vec![dynamic(vec![predicate], lit(true))]);
        let line = displayable(plan.as_ref()).one_line().to_string();
        for expected in ["partitions=4", "fetch=10", "dynamic_filters=1"] {
            assert!(line.contains(expected), "{kind:?}: {expected}: {line}");
        }
        assert!(!line.contains("dictionary_id"), "{kind:?}: {line}");
        assert!(plan.properties().output_ordering().is_none(), "{kind:?}");

        // Only the verbose form names the generation and the dictionary.
        let verbose = displayable(plan.as_ref()).indent(true).to_string();
        let id = fixture.dictionary.dictionary_id();
        for expected in ["generation=".to_owned(), format!("dictionary_id={id}")] {
            assert!(
                verbose.contains(&expected),
                "{kind:?}: {expected}: {verbose}"
            );
        }
    }
}

#[tokio::test]
async fn fetch_limits_rows() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
        for (fetch, rows) in [(2, 2), (0, 0), (100, 4)] {
            let limited = plan
                .with_fetch(Some(fetch))
                .expect("the scan takes a fetch");
            assert_eq!(limited.fetch(), Some(fetch), "{kind:?}");
            assert_eq!(
                fixture.row_count(Arc::clone(&limited)).await,
                rows,
                "{kind:?}: fetch {fetch}"
            );
            if fetch > 0 {
                assert_eq!(metric(&limited, "window_applied"), Some(1), "{kind:?}");
            }
        }
        // The first rows read fail the residual check, so the scan takes no window: it
        // stops once it has emitted the row.
        let repeated = fixture.scan(&default_graph("?x", "?p", "?x"), None).await;
        let limited = repeated
            .with_fetch(Some(1))
            .expect("the scan takes a fetch");
        assert_eq!(
            fixture.rows(Arc::clone(&limited)).await,
            spelled(&[&[A, Q]]),
            "{kind:?}"
        );
        assert_eq!(metric(&limited, "window_applied"), Some(0), "{kind:?}");
    }
}

#[tokio::test]
async fn partitions_cover_the_scan_exactly() {
    let fixture = generated().await;
    let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
    let expected = fixture.rows(partitioned(&plan, 1)).await;
    assert_eq!(expected.len(), 10_000);
    // The scan counts its whole view exactly; a partition's share is an estimate.
    assert_eq!(num_rows(&plan), Precision::Exact(expected.len()));
    for n in 1..=4 {
        let plan = partitioned(&plan, n);
        assert_eq!(plan.properties().output_partitioning().partition_count(), n);
        let mut rows = Vec::new();
        for partition in 0..n {
            rows.extend(fixture.partition_rows(&plan, partition).await);
            assert_eq!(
                partition_num_rows(&plan, Some(partition)),
                Precision::Inexact(expected.len().div_ceil(n)),
                "{n} partitions"
            );
        }
        rows.sort();
        assert_eq!(rows, expected, "{n} partitions");
    }
}

#[tokio::test]
async fn a_fetch_caps_the_statistics() {
    let fixture = generated().await;
    let plan = fixture.scan(&default_graph("?s", "?p", "?o"), None).await;
    let limited = plan.with_fetch(Some(10)).expect("the scan takes a fetch");
    assert_eq!(num_rows(&limited), Precision::Exact(10));
    let bytes = StatisticsContext::new()
        .compute(limited.as_ref(), &StatisticsArgs::new())
        .expect("statistics")
        .total_byte_size;
    assert_eq!(bytes, Precision::Inexact(10 * 3 * size_of::<i64>()));
    assert_eq!(
        partition_num_rows(&limited, Some(0)),
        Precision::Inexact(10)
    );
    // Above the row count, the fetch caps nothing.
    let wide = plan
        .with_fetch(Some(1_000_000))
        .expect("the scan takes a fetch");
    assert_eq!(num_rows(&wide), num_rows(&plan));
}

/// `column >= lo AND column <= hi`.
fn between(column: &Arc<dyn PhysicalExpr>, lo: i64, hi: i64) -> Arc<dyn PhysicalExpr> {
    Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(Arc::clone(column), Operator::GtEq, lit(lo))),
        Operator::And,
        Arc::new(BinaryExpr::new(Arc::clone(column), Operator::LtEq, lit(hi))),
    ))
}

#[tokio::test]
async fn range_keeps_are_measured() {
    let fixture = generated().await;
    let plan = fixture
        .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
        .await;
    let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
    let unfiltered = fixture.rows(Arc::clone(&plan)).await;

    // A range inside the subjects' codes prunes, and its width is recorded.
    let (lo, hi) = (
        fixture.code("<http://ex/s3>").await as i64,
        fixture.code("<http://ex/s6>").await as i64,
    );
    let narrowed = pushed(
        &plan,
        vec![dynamic(
            vec![Arc::clone(&subject)],
            between(&subject, lo, hi),
        )],
    );
    let narrowed_rows = fixture.rows(Arc::clone(&narrowed)).await;
    assert!(narrowed_rows.len() < unfiltered.len());
    assert_eq!(metric(&narrowed, "keeps_applied"), Some(1));
    assert_eq!(
        metric(&narrowed, "keep_range_codes"),
        Some((hi - lo + 1) as usize)
    );

    // A range holding every code of the column keeps every row.
    let covering = pushed(
        &plan,
        vec![dynamic(
            vec![Arc::clone(&subject)],
            between(&subject, 0, i64::MAX),
        )],
    );
    assert_eq!(fixture.rows(Arc::clone(&covering)).await, unfiltered);
    assert_eq!(metric(&covering, "keeps_applied"), Some(1));
}

#[tokio::test]
async fn reset_state_drops_the_dynamic_filters_and_reruns_the_first_poll() {
    for kind in FIXTURE_STORES {
        let fixture = Fixture::new(kind).await;
        // The graph keep, and the subject keep of the dynamic filter, run at the first poll.
        let named = pattern(ActiveGraph::AnyNamedGraph, Some("g"), "?s", "?p", "?o");
        let plan = fixture.scan(&named, None).await;
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 1));
        let code = fixture.code(C).await as i64;
        let narrowed = pushed(
            &plan,
            vec![dynamic(
                vec![Arc::clone(&subject)],
                between(&subject, code, code),
            )],
        );
        assert_eq!(
            fixture.rows(Arc::clone(&narrowed)).await,
            spelled(&[&[G1, C, P, A]]),
            "{kind:?}"
        );
        assert_eq!(metric(&narrowed, "keeps_applied"), Some(2), "{kind:?}");

        let reset = narrowed.reset_state().expect("the state resets");
        assert!(scan_of(&reset).dynamic_filters.is_empty(), "{kind:?}");
        assert_eq!(
            fixture.rows(Arc::clone(&reset)).await,
            spelled(&[&[G1, C, P, A], &[G2, D, P, X_EN]]),
            "{kind:?}"
        );
        assert_eq!(metric(&reset, "keeps_applied"), Some(1), "{kind:?}");
    }
}

#[tokio::test]
async fn dynamic_keeps_narrow_without_losing_rows() {
    let fixture = generated().await;
    let plan = fixture
        .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
        .await;
    let schema = plan.schema();
    let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
    let mut codes = Vec::new();
    for i in [0, 3, 6] {
        let code = fixture.code(&format!("<http://ex/s{i}>")).await;
        codes.push(lit(code as i64));
    }
    let listed = |codes: &[Arc<dyn PhysicalExpr>]| {
        in_list(Arc::clone(&subject), codes.to_vec(), &false, &schema)
            .expect("an IN list")
    };
    let expected: Vec<Vec<Option<String>>> = [0, 3, 6]
        .into_iter()
        .map(|i| vec![ex(&format!("s{i}")), ex(&format!("o{i}"))])
        .collect();

    // CollectLeft: `subject IN (...)`.
    let narrowed = pushed(
        &plan,
        vec![dynamic(vec![Arc::clone(&subject)], listed(&codes))],
    );
    assert_eq!(fixture.rows(Arc::clone(&narrowed)).await, expected);
    assert_eq!(metric(&narrowed, "keeps_applied"), Some(1));
    assert_eq!(metric(&narrowed, "keep_set_codes"), Some(3));

    // Partitioned: a CASE over the hash partitions, each with its own IN list.
    let case = CaseExpr::try_new(
        Some(Arc::new(BinaryExpr::new(
            Arc::clone(&subject),
            Operator::Modulo,
            lit(2i64),
        ))),
        vec![
            (lit(0i64), listed(&codes[..2])),
            (lit(1i64), listed(&codes[2..])),
        ],
        Some(lit(false)),
    )
    .expect("a CASE");
    let narrowed = pushed(
        &plan,
        vec![dynamic(vec![Arc::clone(&subject)], Arc::new(case))],
    );
    assert_eq!(fixture.rows(narrowed).await, expected);

    // A filter on a column the scan does not emit narrows nothing.
    let wider = Schema::new(vec![
        Field::new("s", DataType::Int64, false),
        Field::new("o", DataType::Int64, false),
        Field::new("x", DataType::Int64, true),
    ]);
    let other: Arc<dyn PhysicalExpr> = Arc::new(Column::new("x", 2));
    let filter = in_list(Arc::clone(&other), codes, &false, &wider).expect("an IN list");
    let unchanged = pushed(&plan, vec![dynamic(vec![other], filter)]);
    assert_eq!(fixture.row_count(Arc::clone(&unchanged)).await, 3_334);
    assert_eq!(metric(&unchanged, "keeps_applied"), Some(0));
}

#[tokio::test]
async fn a_subject_keep_narrows_the_planned_index_view() {
    let fixture = generated().await;
    let plan = fixture
        .scan(&default_graph("?s", "<http://ex/p1>", "?o"), None)
        .await;
    let scan = scan_of(&plan);
    assert_eq!(scan.served_component(), Some("index:posg"));
    assert_eq!(scan.partitions.get(), 1);
    // The base sorts `s103` before `s25`; the index sorts their objects `o3` after `o25`. The
    // kept rows may come in either order, as the keep's path decides it, and the scan declares
    // none: they are compared sorted.
    let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
    let mut codes = Vec::new();
    for name in ["s103", "s25"] {
        let code = fixture.code(&format!("<http://ex/{name}>")).await;
        codes.push(lit(code as i64));
    }
    let filter =
        in_list(Arc::clone(&subject), codes, &false, &plan.schema()).expect("an IN list");
    let narrowed = pushed(&plan, vec![dynamic(vec![subject], filter)]);
    let mut rows = fixture.partition_rows(&narrowed, 0).await;
    rows.sort();
    assert_eq!(
        rows,
        [vec![ex("s103"), ex("o3")], vec![ex("s25"), ex("o25")]]
    );
    assert_eq!(metric(&narrowed, "keeps_applied"), Some(1));
    assert_eq!(metric(&narrowed, "keep_set_codes"), Some(2));
}

#[tokio::test]
async fn hash_lookup_dynamic_filter_drops_rows_inside_scan_and_honors_fetch() {
    use datafusion::arrow::array::Int64Array;
    use datafusion::common::NullEquality;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_optimizer::PhysicalOptimizerRule;
    use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};

    let fixture = generated().await;
    let probe = fixture
        .scan(&default_graph("?s", "<http://ex/p0>", "?o"), None)
        .await;

    // Three sparse subjects: their min..max range spans hundreds of rows, while only 3 match.
    let mut wanted = Vec::new();
    for i in [0, 300, 900] {
        wanted.push(fixture.code(&format!("<http://ex/s{i}>")).await as i64);
    }
    let build_schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let build_batch = RecordBatch::try_new(
        Arc::clone(&build_schema),
        vec![Arc::new(Int64Array::from(wanted.clone()))],
    )
    .unwrap();
    let build =
        MemorySourceConfig::try_new_exec(&[vec![build_batch]], build_schema, None)
            .unwrap();

    let join: Arc<dyn ExecutionPlan> = Arc::new(
        HashJoinExec::try_new(
            build,
            probe,
            vec![(
                Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
                Arc::new(Column::new("s", 0)) as Arc<dyn PhysicalExpr>,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    );

    // Force DataFusion to push `range AND hash_lookup` instead of an `IN` list.
    let mut config = ConfigOptions::default();
    config.optimizer.enable_dynamic_filter_pushdown = true;
    config
        .optimizer
        .hash_join_inlist_pushdown_max_distinct_values = 1;

    let optimized = FilterPushdown::new_post_optimization()
        .optimize(join, &config)
        .unwrap();
    let task_ctx = Arc::new(
        TaskContext::default()
            .with_session_config(datafusion::prelude::SessionConfig::from(config)),
    );

    let batches = collect(Arc::clone(&optimized), Arc::clone(&task_ctx))
        .await
        .unwrap();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 3);

    // The scan itself must have emitted only the 3 matching rows (not the entire min..max span).
    let join_node = optimized.downcast_ref::<HashJoinExec>().unwrap();
    let scan_plan = Arc::clone(join_node.right());
    assert!(
        metric(&scan_plan, "rows_read").unwrap_or(0) > 3,
        "expected the min..max range to span more than 3 rows"
    );
    assert_eq!(scan_plan.metrics().and_then(|m| m.output_rows()), Some(3));

    // With `fetch = Some(2)` and the already-populated `hash_lookup` filter, the scan must
    // not apply `view.window(0, 2)` before filtering (which would drop matching rows).
    let fetched = scan_plan.with_fetch(Some(2)).unwrap();
    let fetched_batches = collect(Arc::clone(&fetched), task_ctx).await.unwrap();
    let fetched_rows: usize = fetched_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(fetched_rows, 2);
    assert_eq!(metric(&fetched, "window_applied"), Some(0));
}

/// 3,100 quads of `ex:day`, 100 for each day of January 2008, with the subjects `s0` to `s3099`.
fn days() -> String {
    (0..3_100)
        .map(|i| {
            let day = january(i % 31 + 1);
            format!("<http://ex/s{i}> <http://ex/day> {day} .\n")
        })
        .collect()
}

/// The spelling of a day of January 2008.
fn january(day: usize) -> String {
    format!("\"2008-01-{day:02}\"^^<http://www.w3.org/2001/XMLSchema#date>")
}

fn compare(comparison: ObjectComparison, literal: &str) -> ObjectCondition {
    let literal = Literal::from_str(literal).expect("valid literal spelling");
    ObjectCondition::Compare(comparison, literal)
}

/// `plan` narrowed to the objects that can meet `conditions`; `None` if it stays as it is.
async fn narrowed(
    fixture: &Fixture,
    plan: &Arc<dyn ExecutionPlan>,
    conditions: &[ObjectCondition],
) -> Option<Arc<dyn ExecutionPlan>> {
    let snapshot = fixture.storage.snapshot().await.expect("snapshot");
    snapshot
        .narrow_scan(plan, conditions)
        .await
        .expect("the conditions are checked")
}

#[tokio::test]
async fn conditions_on_the_objects_narrow_the_scan() {
    let conditions = [
        compare(ObjectComparison::GreaterOrEqual, &january(10)),
        // Only the filter of the query checks this, as vortex-rdf orders strings in another way.
        compare(ObjectComparison::Less, "\"x\""),
        compare(ObjectComparison::Less, &january(12)),
    ];
    for kind in FIXTURE_STORES {
        for (indexes, count) in [
            // Without the index, the objects are checked on the rows read.
            (vec![], Precision::Inexact(3_100)),
            (vec![IndexType::SecondaryByCopy], Precision::Exact(200)),
        ] {
            let case = format!("{kind:?}, {indexes:?}");
            let fixture = Fixture::from_nquads(&days(), kind, indexes).await;
            let all = fixture
                .scan(&default_graph("?s", "<http://ex/day>", "?o"), None)
                .await;
            let plan = narrowed(&fixture, &all, &conditions)
                .await
                .expect("the scan is narrowed");
            assert_eq!(num_rows(&plan), count, "{case}");

            let days = [Some(january(10)), Some(january(11))];
            let mut expected = fixture.rows(all).await;
            expected.retain(|row| days.contains(&row[1]));
            assert_eq!(expected.len(), 200, "{case}");
            assert_eq!(fixture.rows(Arc::clone(&plan)).await, expected, "{case}");

            let line = displayable(plan.as_ref()).one_line().to_string();
            let shown = format!("object=[>= {}, < {}]", january(10), january(12));
            assert!(line.contains(&shown), "{case}: {line}");
        }
    }
}

#[tokio::test]
async fn a_narrowed_scan_takes_dynamic_filters() {
    for kind in FIXTURE_STORES {
        let indexes = vec![IndexType::SecondaryByCopy];
        let fixture = Fixture::from_nquads(&days(), kind, indexes).await;
        let all = fixture
            .scan(&default_graph("?s", "<http://ex/day>", "?o"), None)
            .await;
        let conditions = [compare(ObjectComparison::Less, &january(3))];
        let plan = narrowed(&fixture, &all, &conditions)
            .await
            .expect("the scan is narrowed");
        // Of these subjects, only `s0` and `s32` have one of the first two days.
        let subject: Arc<dyn PhysicalExpr> = Arc::new(Column::new("s", 0));
        let mut codes = Vec::new();
        for name in ["s0", "s2", "s32", "s40"] {
            codes.push(lit(
                fixture.code(&format!("<http://ex/{name}>")).await as i64
            ));
        }
        let filter = in_list(Arc::clone(&subject), codes, &false, &plan.schema())
            .expect("an IN list");
        let plan = pushed(&plan, vec![dynamic(vec![subject], filter)]);
        assert_eq!(
            fixture.rows(Arc::clone(&plan)).await,
            [
                vec![ex("s0"), Some(january(1))],
                vec![ex("s32"), Some(january(2))]
            ],
            "{kind:?}"
        );
        assert_eq!(metric(&plan, "keeps_applied"), Some(2), "{kind:?}");

        // Without the dynamic filter of an earlier run, the objects are still narrowed.
        let reset = plan.reset_state().expect("the state resets");
        assert_eq!(fixture.row_count(reset).await, 200, "{kind:?}");
    }
}

#[tokio::test]
async fn a_scan_without_literals_is_empty_once_narrowed_to_them() {
    for kind in FIXTURE_STORES {
        let indexes = vec![IndexType::SecondaryByCopy];
        let fixture = Fixture::from_nquads(FIXTURE_NQUADS, kind, indexes).await;
        for (predicate, literals) in [(Q, 0), (P, 1)] {
            let all = fixture
                .scan(&default_graph("?s", predicate, "?o"), None)
                .await;
            let plan = narrowed(&fixture, &all, &[ObjectCondition::IsLiteral])
                .await
                .expect("the scan is narrowed");
            let case = format!("{kind:?}, {predicate}");
            assert_eq!(num_rows(&plan), Precision::Exact(literals), "{case}");
            assert_eq!(fixture.row_count(plan).await, literals, "{case}");
        }
    }
}

#[tokio::test]
async fn objects_that_vortex_rdf_cannot_decide_stay_in_the_scan() {
    let date = "<http://www.w3.org/2001/XMLSchema#date>";
    let objects = [
        // A day later, a day earlier, and days that the missing timezone leaves open.
        (format!("\"2008-01-02\"^^{date}"), false),
        (format!("\"2007-12-31\"^^{date}"), true),
        (format!("\"2008-01-01Z\"^^{date}"), true),
        (format!("\"2007-12-31Z\"^^{date}"), true),
        (A.to_owned(), false),
    ];
    let nquads = objects
        .iter()
        .map(|(object, _)| format!("{A} <http://ex/day> {object} .\n"))
        .collect::<String>();
    let conditions = [compare(ObjectComparison::Less, &january(1))];
    for kind in FIXTURE_STORES {
        let indexes = vec![IndexType::SecondaryByCopy];
        let fixture = Fixture::from_nquads(&nquads, kind, indexes).await;
        let all = fixture
            .scan(&default_graph("?s", "<http://ex/day>", "?o"), Some(vec![1]))
            .await;
        let plan = narrowed(&fixture, &all, &conditions)
            .await
            .expect("the scan is narrowed");
        let mut expected = objects
            .iter()
            .filter(|(_, stays)| *stays)
            .map(|(object, _)| vec![Some(object.clone())])
            .collect::<Vec<_>>();
        expected.sort();
        assert_eq!(fixture.rows(plan).await, expected, "{kind:?}");
    }
}

#[tokio::test]
async fn scans_stay_as_they_are_without_a_condition_to_check() {
    let fixture = Fixture::new(FixtureStore::Resident).await;
    let all = fixture.scan(&default_graph("?s", P, "?o"), None).await;
    // vortex-rdf does not order strings like SPARQL does.
    let string = [compare(ObjectComparison::Less, "\"x\"")];
    for conditions in [&string[..], &[]] {
        assert!(narrowed(&fixture, &all, conditions).await.is_none());
    }
    // Not a scan of this storage.
    let other: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(all.schema()));
    let conditions = [ObjectCondition::IsLiteral];
    assert!(narrowed(&fixture, &other, &conditions).await.is_none());
}
