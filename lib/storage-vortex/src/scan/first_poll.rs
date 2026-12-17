//! The first poll of a scan: it narrows the view once, for all partitions, and cuts it.

use super::vortex_error;
use crate::dynamic_filters::read_dynamic_filters;
use crate::pattern::ResolvedPattern;
use datafusion::common::Result as DFResult;
use datafusion::common::instant::Instant;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{Count, Time};
use std::num::NonZeroUsize;
use std::sync::Arc;
use vortex_rdf_core::{Keep, QuadColumn, TermCode, VortexRdfStore};

/// The metric counting the keeps of the first poll: the graph's and the dynamic filters'.
pub(super) const KEEPS_APPLIED: &str = "keeps_applied";
/// The metric counting the codes of the first poll's set keeps.
pub(super) const KEEP_SET_CODES: &str = "keep_set_codes";
/// The metric summing the widths (`hi - lo`, saturating) of the first poll's range keeps.
pub(super) const KEEP_RANGE_CODES: &str = "keep_range_codes";
/// The metric counting the keeps of the first poll that were skipped, as they prune nothing.
pub(super) const KEEPS_SKIPPED: &str = "keeps_skipped";
/// The metric counting the windows of the first poll (one at most).
pub(super) const WINDOW_APPLIED: &str = "window_applied";

/// What the first poll of a scan needs to narrow and cut its view for all partitions.
pub(super) struct FirstPoll {
    pub(super) view: VortexRdfStore,
    pub(super) resolved: Arc<ResolvedPattern>,
    pub(super) dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The rows to take from the start of the view, if any.
    pub(super) window: Option<usize>,
    pub(super) partitions: NonZeroUsize,
    pub(super) keeps_applied: Count,
    pub(super) keep_set_codes: Count,
    pub(super) keep_range_codes: Count,
    pub(super) keeps_skipped: Count,
    pub(super) window_applied: Count,
    pub(super) vortex_wait: Time,
    /// The view's code bounds at planning, per quad column.
    pub(super) code_bounds: [Option<(TermCode, TermCode)>; 4],
}

/// Shared result of the first poll: the narrowed partitions and the residual batch filter.
pub(super) struct PreparedScan {
    pub(super) parts: Arc<[VortexRdfStore]>,
    /// The parts of the dynamic filters that hold a `hash_lookup`, evaluated per batch.
    pub(super) residual: Option<Arc<dyn PhysicalExpr>>,
}

impl FirstPoll {
    /// The view, narrowed and cut into at most `partitions` pieces, together with the residual
    /// `hash_lookup` filter to evaluate per batch.
    pub(super) async fn run(self) -> DFResult<Arc<PreparedScan>> {
        let pushed = read_dynamic_filters(&self.dynamic_filters, &self.resolved.outputs)?;
        // In column order, the graph's last: a keep on the subject, which a store sorted by
        // subject locates without a read, narrows first.
        let mut keeps = pushed.keeps;
        keeps.extend(
            self.resolved
                .graph_keep
                .clone()
                .map(|keep| (QuadColumn::G, keep)),
        );

        // A range that covers all the codes of its column admits every row: reading the column
        // to apply it would prune nothing. Skipping a keep is always safe, as keeps only prune.
        let before = keeps.len();
        keeps.retain(|(column, keep)| {
            !covers_bounds(keep, self.code_bounds[*column as usize])
        });
        self.keeps_skipped.add(before - keeps.len());

        if !keeps.is_empty() {
            self.keeps_applied.add(keeps.len());
            self.keep_set_codes.add(
                keeps
                    .iter()
                    .map(|(_, keep)| match keep {
                        Keep::Set(codes) => codes.len(),
                        Keep::Range(..) => 0,
                    })
                    .sum(),
            );
            self.keep_range_codes.add(
                keeps
                    .iter()
                    .map(|(_, keep)| match keep {
                        Keep::Set(_) => 0,
                        Keep::Range(lo, hi) => hi.saturating_sub(*lo) as usize,
                    })
                    .fold(0, usize::saturating_add),
            );
        }

        let mut view = if keeps.is_empty() {
            self.view
        } else {
            waited(&self.vortex_wait, self.view.keep_many(&keeps)).await?
        };
        // Only window the view when no per-batch residual check can drop rows before `fetch`.
        if pushed.residual.is_none()
            && let Some(limit) = self.window
        {
            self.window_applied.add(1);
            view = waited(&self.vortex_wait, view.window(0, limit)).await?;
        }
        let parts = waited(&self.vortex_wait, view.partitions(self.partitions)).await?;
        Ok(Arc::new(PreparedScan {
            parts: parts.into(),
            residual: pushed.residual,
        }))
    }
}

/// Whether `keep` is a range that holds every code in `bounds` (the known bounds of its column).
fn covers_bounds(keep: &Keep, bounds: Option<(TermCode, TermCode)>) -> bool {
    match (keep, bounds) {
        (Keep::Range(lo, hi), Some((min, max))) => lo <= &min && &max < hi,
        _ => false,
    }
}

/// The output of `future`, adding the time until it is there to `wait`.
async fn waited<T>(
    wait: &Time,
    future: impl Future<Output = vortex_rdf_core::Result<T>>,
) -> DFResult<T> {
    let asked = Instant::now();
    let output = future.await;
    wait.add_elapsed(asked);
    output.map_err(vortex_error)
}
