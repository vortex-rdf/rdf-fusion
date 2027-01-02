use super::StoreTestContext;
use crate::assert_plan_snapshot;

/// The average price of the products without a feature, as in BSBM's BI query 4. Instead of going
/// through all pairs of a feature and an offer, the prices of each product are aggregated once.
#[tokio::test]
async fn test_averages_without_the_products_of_a_feature() {
    let ctx = StoreTestContext::setup_with_ttl_str(
        "@prefix : <http://example.org/> .
        :product1 a :Type ; :feature :feature1 , :feature2 .
        :product2 a :Type ; :feature :feature2 , :feature3 .
        :product3 a :OtherType ; :feature :feature1 .
        :offer1 :product :product1 ; :price 10 .
        :offer2 :product :product1 ; :price 20 .
        :offer3 :product :product2 ; :price 40 .
        :offer4 :product :product3 ; :price 80 .",
    )
    .await;
    let query = r"PREFIX : <http://example.org/>
    SELECT ?feature (AVG(?price) AS ?average) WHERE {
        { SELECT DISTINCT ?feature { ?p a :Type ; :feature ?feature } }
        ?product a :Type .
        ?offer :product ?product ; :price ?price .
        FILTER NOT EXISTS { ?product :feature ?feature }
    } GROUP BY ?feature";

    // Both products of the type have the second feature.
    ctx.assert_solution_count(query, 2).await;
    let (logical, physical) = ctx.get_query_plans(query).await;
    assert_plan_snapshot!(logical, @"
    Projection: feature AS feature, ENC_PT(average) AS average
      DecodeObjectIds: columns=[feature]
        AggregateExcept: groupBy=[[feature]], aggr=[[AVG(ENC_TF(price)) AS average]], except=[[feature = __correlated_sq_1.__inner__feature, product = __correlated_sq_1.__inner__product]]
          Aggregate: groupBy=[[feature]], aggr=[[]]
            BasicGraphPattern: projection=[feature],
              QuadPattern: triple_pattern=[?p <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>]
              QuadPattern: triple_pattern=[?p <http://example.org/feature> ?feature]
          BasicGraphPattern: projection=[price, product], columns_to_decode=[price],
            QuadPattern: triple_pattern=[?product <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>]
            QuadPattern: triple_pattern=[?offer <http://example.org/product> ?product]
            QuadPattern: triple_pattern=[?offer <http://example.org/price> ?price]
          SubqueryAlias: __correlated_sq_1
            Projection: product AS __inner__product, feature AS __inner__feature
              QuadPattern: triple_pattern=[?product <http://example.org/feature> ?feature]
    ");
    assert_plan_snapshot!(physical, @"
    ProjectionExec: expr=[feature@0 as feature, ENC_PT(average@1) as average]
      DecodeObjectIdsExec: projections=[decode(feature) as feature, average]
        AggregateExceptExec: gby=[feature@0], aggr=[average], keys=[feature@0]
          AggregateExec: mode=Single, gby=[feature@0 as feature], aggr=[]
            HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(p@0, p@0)], projection=[feature@2]
              ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?p <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as p], file_type=parquet
              ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?p <http://example.org/feature> ?feature], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as p, object@3 as feature], file_type=parquet, predicate=DynamicFilter [ empty ], dynamic_rg_pruning=eligible
          AggregateExec: mode=Partial, gby=[product@1 as product], aggr=[AVG(ENC_TF(price)) as average]
            DecodeObjectIdsExec: projections=[decode(price) as price, product]
              HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(offer@1, offer@0)], projection=[price@3, product@0]
                HashJoinExec: mode=CollectLeft, join_type=Inner, on=[(product@0, product@1)], projection=[product@0, offer@1]
                  ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product], file_type=parquet
                  ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?offer <http://example.org/product> ?product], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as offer, object@3 as product], file_type=parquet, predicate=DynamicFilter [ empty ], dynamic_rg_pruning=eligible
                ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?offer <http://example.org/price> ?price], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as offer, object@3 as price], file_type=parquet, predicate=DynamicFilter [ empty ], dynamic_rg_pruning=eligible
          HashJoinExec: mode=CollectLeft, join_type=RightSemi, on=[(product@0, __inner__product@1)]
            ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Type>], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product], file_type=parquet
            ProjectionExec: expr=[feature@1 as __inner__feature, product@0 as __inner__product]
              ParquetQuadScanExec: active_graph=Default Graph, triple_pattern=[?product <http://example.org/feature> ?feature], blank_node_mode=Variable, file_groups={1 group: [[quad-tables/GPOS/<file>.parquet]]}, projection=[subject@1 as product, object@3 as feature], file_type=parquet, predicate=DynamicFilter [ empty ], dynamic_rg_pruning=eligible
    ");
}
