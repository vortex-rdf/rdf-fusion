use super::StoreTestContext;
use crate::assert_plan_snapshot;
use rdf_fusion::common::{Literal, Term};

/// 90 products with the prices 0 to 9, and 10 products whose price is not a number.
async fn setup_products() -> StoreTestContext {
    let mut ttl = "@prefix : <http://example.org/> .\n".to_owned();
    for i in 0..100 {
        let price = i % 10;
        let price = if i < 90 {
            format!("{price}")
        } else {
            format!("\"{price}\"")
        };
        ttl += &format!(":product{i} :price {price} .\n");
    }
    StoreTestContext::setup_with_ttl_str(&ttl).await
}

#[tokio::test]
async fn test_filter_evaluates_its_conditions_while_decoding() {
    let ctx = setup_products().await;
    let query = "PREFIX : <http://example.org/>
        SELECT ?product WHERE {
            ?product :price ?price .
            FILTER(?price > 2 && ?price < 6)
        }";

    // The prices 3, 4 and 5
    ctx.assert_solution_count(query, 27).await;
    let (_, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(physical, @"
    DecodeObjectIdsExec: projections=[decode(product) as product]
      FilterExec: EBV(GT(ENC_TF(price), 5:4:2)) AND EBV(LT(ENC_TF(price), 5:4:6))@1, projection=[product@0]
        DecodeObjectIdsExec: projections=[product, EBV(GT(ENC_TF(decode(price)), 5:4:2)) AND EBV(LT(ENC_TF(decode(price)), 5:4:6))]
          ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as price], file_type=parquet
    ");
}

#[tokio::test]
async fn test_filter_keeps_decoding_selected_terms() {
    let ctx = setup_products().await;
    let query = "PREFIX : <http://example.org/>
        SELECT ?price WHERE { ?product :price ?price . FILTER(?price > 2) }";

    ctx.assert_solution_count(query, 63).await;
    let (_, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(physical, @"
    FilterExec: EBV(GT(ENC_TF(price@0), 5:4:2))
      DecodeObjectIdsExec: projections=[decode(price) as price]
        ProjectionExec: expr=[price@1 as price]
          ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as price], file_type=parquet
    ");
}

#[tokio::test]
async fn test_aggregates_evaluate_their_arguments_while_decoding() {
    let ctx = setup_products().await;
    let query = "PREFIX : <http://example.org/>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        SELECT (SUM(xsd:integer(xsd:string(?price))) AS ?total) WHERE {
            ?product :price ?price
        }";

    let solutions = ctx.query_solutions(query).await;
    let total = solutions[0].get("total").cloned();
    assert_eq!(total, Some(Term::from(Literal::from(450))));
    let (_, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(physical, @"
    ProjectionExec: expr=[ENC_PT(total@0) as total]
      AggregateExec: mode=Single, gby=[], aggr=[SUM(xsd:integer(xsd:string(ENC_TF(price)))) as total]
        DecodeObjectIdsExec: projections=[xsd:integer(xsd:string(ENC_TF(decode(price))))]
          ProjectionExec: expr=[price@1 as price]
            ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as price], file_type=parquet
    ");
}

/// For `MIN` and `MAX` of a column, DataFusion creates a filter that compares the rows with the
/// current result. It cannot compare typed values. Hence, the optimizer must remove the filter.
#[tokio::test]
async fn test_min_evaluates_its_argument_while_decoding_several_partitions() {
    let ctx = setup_products().await;
    let query = "PREFIX : <http://example.org/>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        SELECT (MIN(xsd:integer(xsd:string(?price))) AS ?min) WHERE {
            { ?product :price ?price } UNION { ?product :price ?price }
        }";

    let solutions = ctx.query_solutions(query).await;

    let min = solutions[0].get("min").cloned();
    assert_eq!(min, Some(Term::from(Literal::from(0))));
    let (_, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(physical, @"
    ProjectionExec: expr=[ENC_PT(min@0) as min]
      AggregateExec: mode=Final, gby=[], aggr=[MIN(xsd:integer(xsd:string(ENC_TF(price)))) as min]
        CoalescePartitionsExec
          AggregateExec: mode=Partial, gby=[], aggr=[MIN(xsd:integer(xsd:string(ENC_TF(price)))) as min]
            DecodeObjectIdsExec: projections=[xsd:integer(xsd:string(ENC_TF(decode(price))))]
              UnionExec
                ProjectionExec: expr=[price@1 as price]
                  ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as price], file_type=parquet
                ProjectionExec: expr=[price@1 as price]
                  ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as price], file_type=parquet
    ");
}
