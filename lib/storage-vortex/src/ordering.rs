//! The order a scan declares: its view's sort order, over its `Int64` id columns.

use crate::pattern::ResolvedPattern;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use std::sync::{Arc, OnceLock};
use vortex_rdf_core::{QuadColumn, SortOrder};

/// Set to `0`, scans declare no order.
const DECLARE_ORDER: &str = "RDF_FUSION_VORTEX_DECLARE_ORDER";

/// Whether scans declare their order: unless `RDF_FUSION_VORTEX_DECLARE_ORDER` is `0`, as read
/// once.
pub(crate) fn declare_order_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os(DECLARE_ORDER).is_none_or(|value| value != "0"))
}

/// The order of the rows a scan of `resolved` emits (one field of `schema` per output) from a
/// view in `order`, or `None` when nothing is known or `enabled` is false.
///
/// The view's sort columns are taken in turn:
/// - bound columns are skipped, as they hold one code;
/// - the order stops at the graph, whose default graph is NULL wherever its code sorts;
/// - it stops at a column that is not emitted, as the columns after it are only sorted within
///   its runs;
/// - it stops at a column of a residual equality.
///
/// The ids are the codes themselves, so they sort alike.
pub(crate) fn declared_ordering(
    order: Option<SortOrder>,
    resolved: &ResolvedPattern,
    schema: &SchemaRef,
    enabled: bool,
) -> Option<LexOrdering> {
    if !enabled {
        return None;
    }
    use QuadColumn::{G, O, P, S};
    let columns = match order? {
        SortOrder::Spog => [S, P, O, G],
        SortOrder::Posg => [P, O, S, G],
        SortOrder::Ospg => [O, S, P, G],
    };

    let mut sort_exprs = Vec::new();
    for column in columns {
        if resolved.is_bound(column) {
            continue;
        }
        if column == G
            || resolved
                .equalities
                .iter()
                .any(|&(left, right)| left == column || right == column)
        {
            break;
        }
        let Some(output) = resolved
            .outputs
            .iter()
            .find(|output| output.column == column)
        else {
            break;
        };
        let Ok(index) = schema.index_of(&output.name) else {
            break;
        };
        sort_exprs.push(PhysicalSortExpr::new_default(Arc::new(Column::new(
            &output.name,
            index,
        ))));
    }
    LexOrdering::new(sort_exprs)
}
