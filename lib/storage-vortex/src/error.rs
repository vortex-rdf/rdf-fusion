//! Errors of the vortex storage.

use datafusion::error::DataFusionError;
use rdf_fusion_common::StorageError;
use rdf_fusion_encoding::object_id::ObjectIdDictionaryError;
use vortex_rdf_core::LayoutStrategy;

/// An error of the read-only vortex storage.
#[derive(Debug, thiserror::Error)]
pub enum VortexStorageError {
    #[error(
        "the vortex storage needs a Dictionary-layout store, but this store uses the {0:?} layout"
    )]
    UnsupportedLayout(LayoutStrategy),
    #[error(
        "the vortex storage needs a store without an append tail, but this store has {0} tail rows"
    )]
    AppendTail(usize),
    #[error("the store has no term dictionary")]
    MissingDictionary,
    #[error("the vortex storage is read-only")]
    ReadOnly,
    #[error("term code {0} is not in the store's dictionary")]
    UnknownCode(u64),
    #[error("cannot parse the term spelling {spelling:?}: {message}")]
    InvalidSpelling { spelling: String, message: String },
    #[error("vortex-rdf broke its decode contract: {0}")]
    Corrupt(&'static str),
    #[error(transparent)]
    Vortex(#[from] vortex_rdf_core::VortexRdfError),
}

impl From<VortexStorageError> for StorageError {
    fn from(value: VortexStorageError) -> Self {
        StorageError::Other(Box::new(value))
    }
}

impl From<VortexStorageError> for DataFusionError {
    fn from(value: VortexStorageError) -> Self {
        DataFusionError::External(Box::new(value))
    }
}

impl From<VortexStorageError> for ObjectIdDictionaryError {
    fn from(value: VortexStorageError) -> Self {
        ObjectIdDictionaryError::Storage(Box::new(value))
    }
}
