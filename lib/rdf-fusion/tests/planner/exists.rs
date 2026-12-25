use super::StoreTestContext;
use crate::assert_plan_snapshot;

#[tokio::test]
async fn test_exists_planner_simple() {
    let ctx = StoreTestContext::setup_basic().await;
    let query = r"SELECT ?s WHERE {
        ?s <http://example.org/p1> <http://example.org/o1> .
        FILTER NOT EXISTS { ?s <http://example.org/p1> <http://example.org/o2> . }
    }";

    let (logical, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(logical, @"
    DecodeObjectIds: columns=[s]
      LeftAnti Join: s = __correlated_sq_1.__inner__s
        QuadPattern: triple_pattern=[?s <http://example.org/p1> <http://example.org/o1>]
        SubqueryAlias: __correlated_sq_1
          Projection: s AS __inner__s
            QuadPattern: triple_pattern=[?s <http://example.org/p1> <http://example.org/o2>]
    ");
    assert_plan_snapshot!(physical, @"
    DecodeObjectIdsExec: projections=[decode(s) as s]
      HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(__inner__s@0, s@0)]
        ProjectionExec: expr=[s@0 as __inner__s]
          ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?s <http://example.org/p1> <http://example.org/o2>], blank_node_mode=Variable, file_groups={1 group: [[]]}, projection=[subject@1 as s], file_type=parquet, predicate=graph@0 IS NULL AND predicate@2 = 1 AND object@3 = 4
        ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?s <http://example.org/p1> <http://example.org/o1>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as s], file_type=parquet
    ");
}

/// The products of a type and the features that they lack, as in BSBM's BI query 4. The outer
/// side has more rows than there are features of products, and `?product a <Type>` tells which of
/// them can match.
#[tokio::test]
async fn test_not_exists_only_builds_on_products_of_the_outer_type() {
    let mut ttl = "@prefix : <http://example.org/> .\n".to_owned();
    for i in 0..40 {
        ttl += &format!(":feature{i} a :Feature .\n");
    }
    for i in 0..100 {
        let ty = if i % 5 == 0 { "Type" } else { "OtherType" };
        let feature = i % 40;
        ttl +=
            &format!(":product{i} a :{ty} ; :price {i} ; :feature :feature{feature} .\n");
    }
    let ctx = StoreTestContext::setup_with_ttl_str(&ttl).await;
    ctx.optimize().await;

    let query = r"PREFIX : <http://example.org/>
    SELECT ?product ?feature WHERE {
        { ?product a :Type ; :price ?price . FILTER(?price >= 50) }
        ?feature a :Feature .
        FILTER NOT EXISTS { ?product :feature ?feature }
    }";

    // 10 of the 20 products with the type cost at least 50. Each has 1 of the 40 features.
    ctx.assert_solution_count(query, 10 * 39).await;
    let (_, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(physical, @"
    DecodeObjectIdsExec: projections=[decode(product) as product, decode(feature) as feature]
      HashJoinExec: mode=CollectLeft, join_type=RightAnti, on=[(__inner__feature@1, feature@1), (__inner__product@0, product@0)]
        HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, __inner__product@0)]
          ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product], file_type=parquet
          ProjectionExec: expr=[product@0 as __inner__product, feature@1 as __inner__feature]
            ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/feature> ?feature], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as feature], file_type=parquet, predicate=DynamicFilter [ empty ], dynamic_rg_pruning=eligible
        CrossJoinExec
          FilterExec: EBV(GEQ(ENC_TF(price), 5:4:50))@1, projection=[product@0]
            DecodeObjectIdsExec: projections=[product, EBV(GEQ(ENC_TF(decode(price)), 5:4:50))]
              HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@0)], projection=[product@0, price@2]
                ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product], file_type=parquet
                ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as price], file_type=parquet, predicate=DynamicFilter [ empty ], dynamic_rg_pruning=eligible
          ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?feature <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Feature>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as feature], file_type=parquet
    ");
}
