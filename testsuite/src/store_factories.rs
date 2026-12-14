use crate::w3c::files::W3CTestRuntime;
use crate::w3c::utils::W3CTestUtils;
use crate::w3c::{StoreConfig, StoreFactory};
use ::rdf_fusion::encoding::QuadStorageEncodingName;
use ::rdf_fusion::execution::RdfFusionContextBuilder;
use ::rdf_fusion::storage::delta::DeltaQuadsStorageBuilder;
use ::rdf_fusion::storage::parquet::{ParquetQuadStorage, RdfParquetLoader};
use ::rdf_fusion::storage::vortex::{VortexOpenMode, VortexQuadStorage};
use ::rdf_fusion::store::Store;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::prelude::SessionConfig;
use deltalake::logstore::{IORuntime, LogStoreRef, StorageConfig, logstore_with};
use futures::stream;
use object_store::ObjectStore;
use object_store::memory::InMemory;
use rdf_fusion_common::{Quad, RdfInput};
use std::mem::take;
use std::num::NonZeroUsize;
use std::sync::Arc;
use tokio::runtime::Handle;
use vortex_rdf_core::{IndexType, LayoutStrategy, RawQuad, VortexRdfStore};

/// Registers a shared [`InMemory`] object store in the given runtime environment and returns a
/// log store backed by it. The same object store must be used both when writing the delta data
/// files and when scanning them (delta scans resolve `memory:///` through the session's object
/// store registry), otherwise the written files are not found during querying.
fn in_memory_delta_log_store(runtime_env: &RuntimeEnv) -> anyhow::Result<LogStoreRef> {
    let memory_store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
    let registry = &runtime_env.object_store_registry;
    let url = url::Url::parse("memory:///").unwrap();
    registry.register_store(&url, Arc::clone(&memory_store));
    let log_store = logstore_with(
        memory_store,
        &url,
        StorageConfig::default().with_io_runtime(IORuntime::RT(Handle::current())),
    )?;
    Ok(log_store)
}

/// Creates the [`Store`] using an in-memory [`DeltaQuadsStorage`](rdf_fusion::storage::delta::DeltaQuadsStorage)
/// with the given `encoding`.
pub fn delta_quads_store_factory(encoding: QuadStorageEncodingName) -> StoreFactory {
    Arc::new(move |mut store_config| {
        Box::pin(async move {
            let log_store = in_memory_delta_log_store(&store_config.runtime_env)?;

            let delta_storage = DeltaQuadsStorageBuilder::new()
                .with_encoding(encoding)
                .with_log_store(log_store)
                .build()
                .await?;

            let store = take(&mut store_config.builder)
                .unwrap_or_default()
                .with_storage(Arc::new(delta_storage))
                .with_runtime_env(Some(Arc::clone(&store_config.runtime_env)))
                .with_single_partition_session_config()
                .try_into()?;
            load_test_graphs(&store, store_config).await?;

            Ok(store)
        })
    })
}

/// Creates the [`Store`] using the [`MemoryQuadStorage`](rdf_fusion::storage::memory::MemoryQuadStorage).
pub fn memory_store_factory() -> StoreFactory {
    Arc::new(|mut store_config| {
        Box::pin(async move {
            let store = take(&mut store_config.builder)
                .unwrap_or_default()
                .in_memory()
                .with_runtime_env(Some(Arc::clone(&store_config.runtime_env)))
                .with_single_partition_session_config()
                .try_into()?;
            load_test_graphs(&store, store_config).await?;

            Ok(store)
        })
    })
}

/// Loads the default and named graphs of `config` into `store`.
async fn load_test_graphs(store: &Store, config: StoreConfig) -> anyhow::Result<()> {
    let utils = W3CTestUtils::new(W3CTestRuntime::new(config.runtime_env));
    for (name, source) in config.default_graphs {
        utils
            .load_to_store_from_source(&source, store, name)
            .await?;
    }
    for (name, source) in config.named_graphs {
        utils
            .load_to_store_from_source(&source, store, name)
            .await?;
    }
    Ok(())
}

/// Creates the [`Store`] using the data dump storage.
pub fn parquet_store_factory(encoding: QuadStorageEncodingName) -> StoreFactory {
    Arc::new(move |mut store_config| {
        Box::pin(async move {
            let output_url = url::Url::parse("memory:///dataset.parquet").unwrap();

            let context = take(&mut store_config.builder)
                .unwrap_or_default()
                .in_memory()
                .with_runtime_env(Some(Arc::clone(&store_config.runtime_env)))
                .with_single_partition_session_config()
                .build()
                .unwrap();

            let loader = RdfParquetLoader::try_new(
                context.session_context().clone(),
                context.create_view(),
                encoding,
                Vec::new(),
            )
            .unwrap();
            let mut inputs = Vec::new();
            for (name, source) in store_config.default_graphs {
                inputs.push(RdfInput::new_with_format(source.url, name, source.format));
            }
            for (name, source) in store_config.named_graphs {
                inputs.push(RdfInput::new_with_format(source.url, name, source.format));
            }

            loader.load_many(inputs, output_url.clone()).await.unwrap();

            let state = context.session_context().state();
            let storage = ParquetQuadStorage::builder(output_url)
                .with_encoding(encoding)
                .build(&state)
                .await
                .unwrap();

            let context = RdfFusionContextBuilder::new()
                .with_storage(Arc::new(storage))
                .with_runtime_env(Some(store_config.runtime_env))
                .with_single_partition_session_config()
                .build()
                .unwrap();

            Ok(Store::new(context))
        })
    })
}

/// Creates the [`Store`] using the read-only vortex storage. The test graphs are loaded into a
/// memory store first, then written to a vortex file that is opened with `mode`.
pub fn vortex_store_factory(
    indexes: Vec<IndexType>,
    mode: VortexOpenMode,
    target_partitions: usize,
) -> StoreFactory {
    Arc::new(move |mut store_config| {
        let indexes = indexes.clone();
        Box::pin(async move {
            let runtime_env = Arc::clone(&store_config.runtime_env);
            let builder = take(&mut store_config.builder)
                .unwrap_or_default()
                .with_runtime_env(Some(Arc::clone(&runtime_env)));
            let memory: Store = RdfFusionContextBuilder::new()
                .in_memory()
                .with_runtime_env(Some(runtime_env))
                .with_single_partition_session_config()
                .try_into()?;
            load_test_graphs(&memory, store_config).await?;

            let quads = memory
                .quads_for_pattern(None, None, None, None)
                .await?
                .try_collect_to_vec()
                .await?;
            vortex_store_from_quads(quads, indexes, mode, target_partitions, builder)
                .await
        })
    })
}

/// Builds a vortex file from `quads` and opens a [`Store`] over it with `builder`, which gets
/// the vortex storage and a session config for `target_partitions`.
pub async fn vortex_store_from_quads(
    quads: Vec<Quad>,
    indexes: Vec<IndexType>,
    mode: VortexOpenMode,
    target_partitions: usize,
    builder: RdfFusionContextBuilder,
) -> anyhow::Result<Store> {
    let raw = quads
        .iter()
        .map(|q| Ok(RawQuad::from_quad(q)))
        .collect::<Vec<_>>();
    let built = VortexRdfStore::from_quads(
        stream::iter(raw),
        LayoutStrategy::Dictionary,
        indexes,
    )
    .await?;
    let bytes = built.to_bytes().await?;

    let file = tempfile::NamedTempFile::new()?;
    tokio::fs::write(file.path(), bytes).await?;
    let storage = VortexQuadStorage::open(file.path(), mode).await?;
    drop(file);
    // With several partitions, even the small test stores split, so the partitioned plans run.
    let storage = if target_partitions > 1 {
        storage.with_min_rows_per_partition(NonZeroUsize::MIN)
    } else {
        storage
    };

    let builder = builder.with_storage(Arc::new(storage));
    let builder = if target_partitions == 1 {
        builder.with_single_partition_session_config()
    } else {
        builder.with_session_config(Some(
            SessionConfig::new()
                .with_batch_size(8192)
                .with_target_partitions(target_partitions),
        ))
    };
    Ok(Store::new(builder.build()?))
}
