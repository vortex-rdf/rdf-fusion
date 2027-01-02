use crate::common::StoreTestContext;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::SessionConfig;
use futures::TryStreamExt;
use rdf_fusion::common::Term;
use rdf_fusion::common::config::{OptimizationLevel, RdfFusionOptions};
use rdf_fusion::execution::results::QueryResults;
use rdf_fusion::execution::sparql::QueryOptions;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Evaluating an unbound variable is an error, and only `COUNT` removes errors. See
/// <https://www.w3.org/TR/sparql11-query/#setFunctions>.
///
/// Does not include `SAMPLE`, as it may return any value.
#[tokio::test]
async fn unbound_value_is_error_for_all_aggregates_except_count() {
    let ctx = StoreTestContext::new_in_memory();

    let aggregates = "(COUNT(?x) AS ?count) (SUM(?x) AS ?sum) (AVG(?x) AS ?avg)
        (MIN(?x) AS ?min) (MAX(?x) AS ?max) (GROUP_CONCAT(STR(?x)) AS ?concat)
        (GROUP_CONCAT(DISTINCT STR(?x)) AS ?distinct_concat)";
    let without_group_by = format!("SELECT {aggregates} {{ VALUES ?x {{ 1 UNDEF 3 }} }}");
    let with_group_by = format!(
        "SELECT ?g {aggregates} {{
            VALUES (?g ?x) {{ (1 1) (1 UNDEF) (1 3) (2 2) (2 2) }}
        }} GROUP BY ?g ORDER BY ?g"
    );

    assert_eq!(query(&ctx, &without_group_by).await, ["count=2"]);
    assert_eq!(
        query(&ctx, &with_group_by).await,
        [
            "g=1 count=2",
            "g=2 count=2 sum=4 avg=2 min=2 max=2 concat=2 2 distinct_concat=2"
        ]
    );
}

#[tokio::test]
async fn sum_and_avg_are_the_same_if_partial_aggregation_is_skipped() {
    let ctx = store_with_subjects_of_value("1").await;
    assert_eq!(aggregate_per_subject(&ctx, "SUM", "").await, ["1"]);
    assert_eq!(aggregate_per_subject(&ctx, "AVG", "").await, ["1"]);

    let ctx = store_with_subjects_of_value("'a string'").await;
    assert_eq!(aggregate_per_subject(&ctx, "SUM", "").await, ["unbound"]);
    assert_eq!(aggregate_per_subject(&ctx, "AVG", "").await, ["unbound"]);
}

#[tokio::test]
async fn unbound_value_is_error_if_partial_aggregation_is_skipped() {
    // Adds a row with an unbound ?value to the group of each subject.
    let unbound_row = "UNION { ?s a ex:Subject }";

    let ctx = store_with_subjects_of_value("1").await;
    assert_eq!(
        aggregate_per_subject(&ctx, "SUM", unbound_row).await,
        ["unbound"]
    );
    assert_eq!(
        aggregate_per_subject(&ctx, "AVG", unbound_row).await,
        ["unbound"]
    );
}

#[tokio::test]
async fn sum_and_avg_with_distinct_use_each_value_once() {
    // Each of the values 1, 2, 3, and 6 occurs in multiple partitions.
    let values = (0..400)
        .map(|i| format!("ex:s{i} ex:value {} .\n", [1, 2, 3, 6][i % 4]))
        .collect::<String>();
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(8);
    let ctx = StoreTestContext::new_in_memory_with_config(config);
    ctx.load_ttl_str(&format!("@prefix ex: <http://example.org/> .\n{values}"))
        .await;

    let aggregates = "(SUM(DISTINCT ?value) AS ?sum) (AVG(DISTINCT ?value) AS ?avg)";
    let without_group_by = format!("SELECT {aggregates} {{ ?s ?p ?value }}");
    let with_group_by = format!("SELECT {aggregates} {{ ?s ?p ?value }} GROUP BY ?p");

    assert_eq!(query(&ctx, &without_group_by).await, ["sum=12 avg=3"]);
    assert_eq!(query(&ctx, &with_group_by).await, ["sum=12 avg=3"]);
}

/// Multiple `DISTINCT` aggregates on different variables bypass DataFusion's
/// `SingleDistinctToGroupBy` rule and directly exercise `DistinctAccumulator`.
#[tokio::test]
async fn multiple_distinct_aggregates_on_different_variables() {
    let triples = (0..400)
        .map(|i| {
            format!(
                "ex:s{i} ex:g {} ; ex:a {} ; ex:b {} .\n",
                i % 2,
                [1, 2, 3, 6][i % 4],
                [10, 20, 30][i % 3],
            )
        })
        .collect::<String>();
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(8);
    let ctx = StoreTestContext::new_in_memory_with_config(config);
    ctx.load_ttl_str(&format!("@prefix ex: <http://example.org/> .\n{triples}"))
        .await;

    let aggregates = "(SUM(DISTINCT ?a) AS ?sum_a) (AVG(DISTINCT ?b) AS ?avg_b)";
    let without_group_by = format!(
        "PREFIX ex: <http://example.org/>
        SELECT {aggregates} {{ ?s ex:a ?a ; ex:b ?b }}"
    );
    let with_group_by = format!(
        "PREFIX ex: <http://example.org/>
        SELECT ?g {aggregates} {{ ?s ex:g ?g ; ex:a ?a ; ex:b ?b }}
        GROUP BY ?g ORDER BY ?g"
    );

    // Distinct ?a = {1, 2, 3, 6} -> sum = 12; distinct ?b = {10, 20, 30} -> avg = 20.
    assert_eq!(query(&ctx, &without_group_by).await, ["sum_a=12 avg_b=20"]);
    // Group 0 (even i): ?a in {1, 3} -> sum = 4; ?b in {10, 20, 30} -> avg = 20.
    // Group 1 (odd i):  ?a in {2, 6} -> sum = 8; ?b in {10, 20, 30} -> avg = 20.
    assert_eq!(
        query(&ctx, &with_group_by).await,
        ["g=0 sum_a=4 avg_b=20", "g=1 sum_a=8 avg_b=20"]
    );
}

/// According to the specification, the average of only unbound values is 0. We return unbound, as
/// Oxigraph does, to be consistent with `SUM`.
#[tokio::test]
async fn sum_and_avg_are_zero_without_values_but_unbound_with_only_unbound_values() {
    let ctx = StoreTestContext::new_in_memory();

    let aggregates = "(SUM(?x) AS ?sum) (AVG(?x) AS ?avg)";
    let no_values = format!("SELECT {aggregates} {{ VALUES ?x {{ }} }}");
    let only_unbound = format!("SELECT {aggregates} {{ VALUES ?x {{ UNDEF UNDEF }} }}");
    let only_unbound_in_group_2 = format!(
        "SELECT ?g {aggregates} {{
            VALUES (?g ?x) {{ (1 4) (2 UNDEF) (2 UNDEF) }}
        }} GROUP BY ?g ORDER BY ?g"
    );

    assert_eq!(query(&ctx, &no_values).await, ["sum=0 avg=0"]);
    assert_eq!(query(&ctx, &only_unbound).await, [""]);
    assert_eq!(
        query(&ctx, &only_unbound_in_group_2).await,
        ["g=1 sum=4 avg=4", "g=2"]
    );
}

/// Without the optimizer, this goes through all pairs of a feature and an offer. Otherwise, the
/// offers of each product are aggregated once.
#[tokio::test]
async fn aggregates_without_the_rows_of_a_subquery_are_the_same_at_all_optimization_levels()
 {
    // A product has the features that divide its number. So all products have feature 1, and no
    // offer remains for it. Product 42 has neither feature 4 nor 5, whose sums are an error.
    let mut ttl = "@prefix ex: <http://example.org/> .\n".to_owned();
    for product in 1..=60 {
        for feature in (1..=7).filter(|feature| product % feature == 0) {
            ttl += &format!("ex:product{product} ex:feature {feature} .\n");
        }
        for offer in 0..product % 4 {
            let price = match product {
                42 => "'unknown'".to_owned(),
                _ => format!("{}", product * 10 + offer),
            };
            let offer = format!("ex:offer{product}_{offer}");
            ttl +=
                &format!("{offer} ex:product ex:product{product} ; ex:price {price} .\n");
        }
    }
    let pairs = "{ SELECT DISTINCT ?feature { ?p ex:feature ?feature } }
        ?offer ex:product ?product ; ex:price ?price .
        FILTER NOT EXISTS { ?product ex:feature ?feature }";
    let queries = [
        format!(
            "SELECT ?feature (COUNT(*) AS ?offers) (SUM(?price) AS ?sum) (AVG(?price) AS ?avg)
                (MIN(?price) AS ?min) (MAX(?price) AS ?max)
            {{ {pairs} }} GROUP BY ?feature ORDER BY ?feature"
        ),
        // The product identifies a row, and is also counted.
        format!(
            "SELECT ?name (COUNT(?product) AS ?products) (MAX(STR(?product)) AS ?last)
            {{ {pairs} }} GROUP BY (STR(?feature) AS ?name) ORDER BY ?name"
        ),
        // Without any aggregate, these are the features for which an offer remains.
        format!("SELECT ?feature {{ {pairs} }} GROUP BY ?feature ORDER BY ?feature"),
    ]
    .map(|query| format!("PREFIX ex: <http://example.org/> {query}"));

    let mut answers = Vec::new();
    for level in [
        OptimizationLevel::None,
        OptimizationLevel::Default,
        OptimizationLevel::Full,
    ] {
        let mut options = RdfFusionOptions::default();
        options.execution.optimization_level = level;
        let mut config = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(8);
        config.options_mut().extensions.insert(options);
        let ctx = StoreTestContext::new_in_memory_with_config(config);
        ctx.load_ttl_str(&ttl).await;

        let mut answers_at_level = Vec::new();
        for text in &queries {
            let (_, plan) = ctx.get_query_plans(text).await;
            let is_optimized = level != OptimizationLevel::None;
            assert_eq!(plan.contains("AggregateExceptExec"), is_optimized, "{plan}");
            answers_at_level.push(query(&ctx, text).await);
        }
        answers.push(answers_at_level);
    }
    for (query, first) in answers[0].iter().zip([
        "feature=2 offers=60 sum=18345 avg=305.75 min=10 max=592",
        "name=2 products=60 last=http://example.org/product9",
        "feature=2",
    ]) {
        assert_eq!(query.len(), 6, "{query:?}");
        assert_eq!(query[0], first);
    }
    assert_eq!(answers[1], answers[0]);
    assert_eq!(answers[2], answers[0]);
}

/// Executes the `query` and returns one line per solution, without unbound variables. Expects
/// literals only.
async fn query(ctx: &StoreTestContext, query: &str) -> Vec<String> {
    let QueryResults::Solutions(solutions) = ctx.store.query(query).await.unwrap() else {
        panic!("Expected solutions for {query}");
    };
    let solutions: Vec<_> = solutions.try_collect().await.unwrap();
    solutions
        .iter()
        .map(|solution| {
            let bindings = solution.iter().map(|(variable, term)| match term {
                Term::Literal(literal) => {
                    format!("{}={}", variable.as_str(), literal.value())
                }
                term => panic!("Expected a literal, but got {term}"),
            });
            bindings.collect::<Vec<_>>().join(" ")
        })
        .collect()
}

/// Creates a store with many subjects that all have the given `value`.
async fn store_with_subjects_of_value(value: &str) -> StoreTestContext {
    let quads = (0..400)
        .map(|i| format!("ex:s{i} a ex:Subject ; ex:value {value} .\n"))
        .collect::<String>();

    let ctx =
        StoreTestContext::new_in_memory_with_config(skip_partial_aggregation_early());
    ctx.load_ttl_str(&format!("@prefix ex: <http://example.org/> .\n{quads}"))
        .await;
    ctx
}

/// DataFusion skips the partial aggregation if it hardly reduces the number of rows. By default, it
/// decides this after 100k rows. This config decides it after the first batch.
fn skip_partial_aggregation_early() -> SessionConfig {
    let mut config = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(8);
    let options = &mut config.options_mut().execution;
    options.skip_partial_aggregation_probe_rows_threshold = 1;
    options.skip_partial_aggregation_probe_ratio_threshold = 0.1;
    config
}

/// Aggregates the values of each subject and returns the distinct results. The `additional_rows` are
/// appended to the pattern that matches the values.
async fn aggregate_per_subject(
    ctx: &StoreTestContext,
    aggregate: &str,
    additional_rows: &str,
) -> Vec<String> {
    let query = format!(
        "PREFIX ex: <http://example.org/>
        SELECT ({aggregate}(?value) AS ?result) WHERE {{
            {{ ?s ex:value ?value }} {additional_rows}
        }} GROUP BY ?s"
    );
    let (results, explanation) = ctx
        .store
        .explain_query_opt(&query, QueryOptions::default())
        .await
        .unwrap();
    let QueryResults::Solutions(solutions) = results else {
        panic!("Expected solutions for {query}");
    };
    let solutions: Vec<_> = solutions.try_collect().await.unwrap();
    assert_partial_aggregation_was_skipped(&explanation.execution_plan);

    let results: BTreeSet<_> = solutions
        .iter()
        .map(|solution| match solution.get("result") {
            Some(Term::Literal(literal)) => literal.value().to_owned(),
            Some(term) => term.to_string(),
            None => "unbound".to_owned(),
        })
        .collect();
    results.into_iter().collect()
}

/// Asserts that rows skipped the partial aggregation while executing `plan`.
fn assert_partial_aggregation_was_skipped(plan: &Arc<dyn ExecutionPlan>) {
    let mut skipped_rows = 0;
    plan.apply(|node| {
        skipped_rows += node
            .metrics()
            .and_then(|metrics| metrics.sum_by_name("skipped_aggregation_rows"))
            .map_or(0, |value| value.as_usize());
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert!(skipped_rows > 0, "The partial aggregation was not skipped");
}
