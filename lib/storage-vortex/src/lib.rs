//! A read-only quad storage over [vortex-rdf](https://crates.io/crates/vortex-rdf-core) stores.
//!
//! # What it is
//!
//! [`VortexQuadStorage`] serves a vortex-rdf store with the Dictionary layout and no append tail.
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
//! // Memory-maps the file; `VortexOpenMode::InMemory` reads it into memory instead.
//! let storage = VortexQuadStorage::open("data.vortex", VortexOpenMode::Mapped).await?;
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
//! - the dynamic filters of hash joins, as keeps on the join columns (sets, or ranges), at the
//!   first poll; a range that holds all codes of its column is skipped;
//! - a `LIMIT`, as a window over the view, when no repeated variable needs a check;
//! - partitioning: contiguous pieces of the view, in the view's order.
//!
//! Scans declare the order of the view on `Int64` id columns. Set
//! `RDF_FUSION_VORTEX_DECLARE_ORDER=0` to declare no order at all.
//!
//! # Partitions
//!
//! A scan gets one partition per 65,536 rows (at most one per target partition). Use
//! [`VortexQuadStorage::with_min_rows_per_partition`] to change the rows per partition; the CLI
//! reads the environment variable `RDF_FUSION_VORTEX_MIN_ROWS_PER_PARTITION` (a positive integer).

mod convert;
mod dictionary;
mod dynamic_filters;
mod error;
mod ordering;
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
