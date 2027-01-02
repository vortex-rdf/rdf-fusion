use super::conditions::object_condition;
use super::planner::BgpPlanner;
use datafusion::common::{DataFusionError, Result as DFResult};
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::physical_plan::ExecutionPlan;
use futures::future::try_join_all;
use rdf_fusion_common::{StorageError, TermPattern};
use rdf_fusion_encoding::RdfFusionEncodings;
use rdf_fusion_extensions::storage::{ObjectCondition, QuadStorageSnapshot};
use rdf_fusion_logical::quad_pattern::QuadPatternNode;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// The storage that holds the quads of a basic graph pattern.
pub(super) struct BgpStorage {
    pub(super) snapshot: Arc<dyn QuadStorageSnapshot>,
    /// The encodings of the constants in the filters.
    pub(super) encodings: RdfFusionEncodings,
}

impl BgpStorage {
    /// Narrows `scan` to the objects that can meet `conditions`, if the storage supports it (see
    /// [`QuadStorageSnapshot::narrow_scan`]).
    pub(super) async fn narrow_scan(
        &self,
        scan: &Arc<dyn ExecutionPlan>,
        conditions: &[ObjectCondition],
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        self.snapshot
            .narrow_scan(scan, conditions)
            .await
            .map_err(|err: StorageError| DataFusionError::External(Box::new(err)))
    }
}

impl BgpPlanner {
    /// Narrows the scans of the patterns whose objects `filters` compare with literals, such as
    /// `?review ex:date ?date FILTER(?date < "2008-02-01"^^xsd:date)`.
    ///
    /// The storage may find these objects without reading the others. It then also knows how many
    /// quads are left, which the order of the joins depends on. The filters must still be applied.
    pub(super) async fn narrow_scans<'a>(
        &self,
        patterns: &[&LogicalPlan],
        scans: Cow<'a, [Arc<dyn ExecutionPlan>]>,
        filters: &[Expr],
    ) -> DFResult<Cow<'a, [Arc<dyn ExecutionPlan>]>> {
        let Some(storage) = &self.storage else {
            return Ok(scans);
        };
        let mut conditions = HashMap::<_, Vec<_>>::new();
        for filter in filters {
            if let Some((variable, condition)) =
                object_condition(filter, &storage.encodings)
            {
                conditions.entry(variable).or_default().push(condition);
            }
        }
        if conditions.is_empty() {
            return Ok(scans);
        }

        let narrowed = patterns.iter().zip(scans.iter()).map(|(pattern, scan)| {
            let conditions = quad_pattern(pattern)
                .and_then(object_variable)
                .and_then(|object| conditions.get(object));
            async move {
                let narrowed = match conditions {
                    Some(conditions) => storage.narrow_scan(scan, conditions).await?,
                    None => None,
                };
                Ok::<_, DataFusionError>(narrowed.unwrap_or_else(|| Arc::clone(scan)))
            }
        });
        Ok(Cow::Owned(try_join_all(narrowed).await?))
    }
}

/// The quad pattern that `plan` is.
pub(super) fn quad_pattern(plan: &LogicalPlan) -> Option<&QuadPatternNode> {
    match plan {
        LogicalPlan::Extension(extension) => extension.node.as_any().downcast_ref(),
        _ => None,
    }
}

/// The name of the variable in the object position of `pattern`.
pub(super) fn object_variable(pattern: &QuadPatternNode) -> Option<&str> {
    match &pattern.quad_pattern().triple_pattern.object {
        TermPattern::Variable(variable) => Some(variable.as_str()),
        _ => None,
    }
}
