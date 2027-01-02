//! A read-only quad storage over [vortex-rdf](https://crates.io/crates/vortex-rdf-core) stores.
//!
//! # What it is
//!
//! [`VortexQuadStorage`] serves a vortex-rdf store with a Dictionary layout.
//! It is read-only: transactions are refused. The store's `u64` term codes become RDF Fusion's
//! `Int64` object ids without a copy, and [`VortexObjectIdDictionary`] decodes them back to terms.
//! The default graph's code is NULL in the graph column.
//!
//! # Opening a store
//!
//! ```no_run
//! # async fn open() -> Result<(), rdf_fusion_storage_vortex::VortexStorageError> {
//! use rdf_fusion_storage_vortex::{VortexOpenMode, VortexQuadStorage};
//!
//! // Reads the file on demand; `VortexOpenMode::InMemory` loads it whole instead.
//! let storage = VortexQuadStorage::open("data.vortex", VortexOpenMode::FileBacked).await?;
//! # Ok(())
//! # }
//! ```
//!
//! [`VortexQuadStorage::from_store`] wraps a store that is already open. Build `.vortex` files
//! with vortex-rdf's CLI (`vortex-rdf-cli serialize --layout dictionary`).
//!
//! # Pushdowns
//!
//! A scan ([`VortexQuadScanExec`]) pushes the following into vortex-rdf:
//! - the constants of the pattern, and the active graphs, as matches (index-served when the store
//!   has the index);
//! - the comparisons of its object with literals in the filters of the query, as a keep on the
//!   objects. The dictionary of a store is ordered by the types and values of its terms, so the
//!   terms that can pass are ranges of codes, which vortex-rdf finds without decoding the others.
//!   As it finds them while planning, the order of the joins depends on the number of rows left.
//!   The filter still checks each of these rows;
//! - the dynamic filters of hash joins, as keeps on the join columns (sets, or ranges), at the
//!   first poll; vortex-rdf drops a keep that holds all codes of its column, and serves a keep on
//!   an index-served view through the index (a search of its run, or the kept subjects located in
//!   the subject-sorted base). A join's `hash_lookup`, which no keep expresses, is checked on each
//!   batch instead;
//! - a `LIMIT`, as a window over the view, when no repeated variable or `hash_lookup` needs a
//!   check on the batches;
//! - partitioning: contiguous pieces of the view, in the view's order.
//!
//! # Partitions
//!
//! A scan gets one partition per 65,536 rows (at most one per target partition). Use
//! [`VortexQuadStorage::with_min_rows_per_partition`] to change the rows per partition; the CLI
//! reads the environment variable `RDF_FUSION_VORTEX_MIN_ROWS_PER_PARTITION` (a positive integer).

mod dictionary;
mod dynamic_filters;
mod error;
mod object_conditions;
mod pattern;
mod scan;
mod snapshot;
mod statistics;
mod storage;
#[cfg(test)]
mod test_util;

pub use dictionary::VortexObjectIdDictionary;
pub use error::VortexStorageError;
pub use scan::VortexQuadScanExec;
pub use snapshot::VortexQuadStorageSnapshot;
pub use storage::{VortexOpenMode, VortexQuadStorage};
