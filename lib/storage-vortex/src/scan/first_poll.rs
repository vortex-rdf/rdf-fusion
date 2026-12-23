//! The first poll of a scan: it narrows the view once, for all partitions, and cuts it.

use super::vortex_error;
use crate::dynamic_filters::read_dynamic_filters;
use crate::pattern::ResolvedPattern;
use datafusion::common::Result as DFResult;
use datafusion::common::instant::Instant;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, Time,
};
use std::num::NonZeroUsize;
use std::sync::Arc;
use vortex_rdf_core::{Keep, QuadColumn, TermCode, VortexRdfStore};

/// The metric counting the keeps of the first poll: the graph's and the dynamic filters'.
const KEEPS_APPLIED: &str = "keeps_applied";
/// The metric counting the codes of the first poll's set keeps.
const KEEP_SET_CODES: &str = "keep_set_codes";
/// The metric summing the widths (`hi - lo`, saturating) of the first poll's range keeps.
const KEEP_RANGE_CODES: &str = "keep_range_codes";
/// The metric counting the keeps of the first poll that were skipped, as they prune nothing.
const KEEPS_SKIPPED: &str = "keeps_skipped";
/// The metric counting the windows of the first poll (one at most).
const WINDOW_APPLIED: &str = "window_applied";

/// What the first poll of a scan needs to narrow and cut its view for all partitions.
pub(super) struct FirstPoll {
    pub(super) view: VortexRdfStore,
    pub(super) resolved: Arc<ResolvedPattern>,
    pub(super) dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// The most rows the scan's consumer needs.
    pub(super) fetch: Option<usize>,
    pub(super) partitions: NonZeroUsize,
    /// The view's code bounds at planning, per quad column.
    pub(super) code_bounds: [Option<(TermCode, TermCode)>; 4],
    pub(super) metrics: FirstPollMetrics,
}

/// The metrics of a first poll, which every partition registers: the first to poll runs it.
pub(super) struct FirstPollMetrics {
    keeps_applied: Count,
    keep_set_codes: Count,
    keep_range_codes: Count,
    keeps_skipped: Count,
    window_applied: Count,
    vortex_wait: Time,
}

impl FirstPollMetrics {
    /// The metrics of `partition`, whose waits for vortex-rdf add to `vortex_wait`.
    pub(super) fn new(
        metrics: &ExecutionPlanMetricsSet,
        partition: usize,
        vortex_wait: Time,
    ) -> Self {
        let counter = |name| MetricBuilder::new(metrics).counter(name, partition);
        Self {
            keeps_applied: counter(KEEPS_APPLIED),
            keep_set_codes: counter(KEEP_SET_CODES),
            keep_range_codes: counter(KEEP_RANGE_CODES),
            keeps_skipped: counter(KEEPS_SKIPPED),
            window_applied: counter(WINDOW_APPLIED),
            vortex_wait,
        }
    }

    /// Counts the `keeps` that the first poll applies, and their codes.
    fn record_keeps(&self, keeps: &[(QuadColumn, Keep)]) {
        let (mut set_codes, mut range_codes) = (0, 0_usize);
        for (_, keep) in keeps {
            match keep {
                Keep::Set(codes) => set_codes += codes.len(),
                Keep::Range(lo, hi) => {
                    range_codes =
                        range_codes.saturating_add(hi.saturating_sub(*lo) as usize);
                }
            }
        }
        self.keeps_applied.add(keeps.len());
        self.keep_set_codes.add(set_codes);
        self.keep_range_codes.add(range_codes);
    }
}

/// Shared result of the first poll: the view's partitions and the residual batch filter.
pub(super) struct PreparedScan {
    /// The narrowed view's pieces, in its order: fewer than the partitions for a small view.
    pub(super) parts: Vec<VortexRdfStore>,
    /// The parts of the dynamic filters that hold a `hash_lookup`, evaluated per batch.
    pub(super) residual: Option<Arc<dyn PhysicalExpr>>,
}

impl FirstPoll {
    /// The view, narrowed and cut into at most `partitions` pieces, together with the residual
    /// `hash_lookup` filter to evaluate per batch.
    pub(super) async fn run(self) -> DFResult<PreparedScan> {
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
        self.metrics.keeps_skipped.add(before - keeps.len());
        self.metrics.record_keeps(&keeps);

        let wait = &self.metrics.vortex_wait;
        let mut view = if keeps.is_empty() {
            self.view
        } else {
            waited(wait, self.view.keep_many(&keeps)).await?
        };
        // The rows that the per-batch checks (repeated variables, `hash_lookup`) drop are unknown
        // before the read: then the partitions stop after `fetch` rows instead.
        let window = self
            .fetch
            .filter(|_| self.resolved.equalities.is_empty() && pushed.residual.is_none());
        if let Some(limit) = window {
            self.metrics.window_applied.add(1);
            view = waited(wait, view.window(0, limit)).await?;
        }
        Ok(PreparedScan {
            parts: waited(wait, view.partitions(self.partitions)).await?,
            residual: pushed.residual,
        })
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
///
/// `future` is boxed: vortex-rdf's view futures take about 10 KB, past the workspace's
/// `future-size-threshold`, and would otherwise be part of the scan's own future.
fn waited<T>(
    wait: &Time,
    future: impl Future<Output = vortex_rdf_core::Result<T>>,
) -> impl Future<Output = DFResult<T>> {
    let future = Box::pin(future);
    async move {
        let asked = Instant::now();
        let output = future.await;
        wait.add_elapsed(asked);
        output.map_err(vortex_error)
    }
}
