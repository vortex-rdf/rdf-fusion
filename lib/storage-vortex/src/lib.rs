//! Read-only quad storage over vortex-rdf Dictionary stores: term codes become rdf-fusion's Int64 object ids without a copy.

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
