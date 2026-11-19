//! Read-only quad storage over vortex-rdf Dictionary stores: term codes become rdf-fusion's Int64 object ids without a copy.

mod convert;
mod dictionary;
mod error;
mod pattern;
mod scan;
mod statistics;
#[cfg(test)]
mod test_util;

pub use dictionary::VortexObjectIdDictionary;
pub use error::VortexStorageError;
pub use scan::VortexQuadScanExec;
