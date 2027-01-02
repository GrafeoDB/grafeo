//! # Grafeo
//!
//! A high-performance, embeddable graph database with a Rust core and no required
//! C dependencies. Optional allocators (jemalloc/mimalloc) and TLS use C libraries
//! for performance.
//!
//! If you're new here, start with [`GrafeoDB`] - that's your entry point for
//! creating databases and running queries. Grafeo uses GQL (the ISO standard)
//! by default, but you can enable other query languages through feature flags.
//!
//! ## Query Languages
//!
//! | Feature | Language | Notes |
//! | ------- | -------- | ----- |
//! | `gql` | GQL | ISO standard, enabled by default |
//! | `cypher` | Cypher | Neo4j-style queries |
//! | `sparql` | SPARQL | For RDF triple stores |
//! | `gremlin` | Gremlin | Apache TinkerPop traversals |
//! | `graphql` | GraphQL | Schema-based queries |
//! | `sql-pgq` | SQL/PGQ | SQL:2023 GRAPH_TABLE |
//!
//! Use the `full` feature to enable everything.
//!
//! ## Quick Start
//!
//! ```rust
//! use grafeo::GrafeoDB;
//!
//! // Create an in-memory database
//! let db = GrafeoDB::new_in_memory();
//! let mut session = db.session();
//!
//! // Add a person
//! session.execute("INSERT (:Person {name: 'Alix', age: 30})")?;
//!
//! // Find them
//! let result = session.execute("MATCH (p:Person) RETURN p.name")?;
//! # Ok::<(), grafeo::Error>(())
//! ```
//!
//! ## Durability
//!
//! The default features (`embedded`) include the `storage` group (since 0.6.4):
//! [`GrafeoDB::open`] logs each commit beside the database file, so a commit
//! survives a crash, and a query past `Config::with_query_memory_limit` spills to
//! disk or fails instead of growing. A build without the `wal` feature
//! (`default-features = false`, or the `edge` profile) reaches the file only
//! when the database checkpoints, so a process that crashes loses every commit
//! since.
//!
//! ## Stability
//!
//! Everything this crate exports is stable unless its documentation has a
//! `# Stability: Experimental` section: a stable item breaks only in a minor
//! release (`0.6` to `0.7`), an experimental one may change in any release.
//! See <https://grafeo.dev/stability/> and <https://grafeo.dev/versioning/>.
//!
#![forbid(unsafe_code)]

//! ## Performance Features
//!
//! Enable platform-optimized memory allocators for 10-20% faster allocations:
//!
//! - `jemalloc` - Linux/macOS (x86_64, aarch64)
//! - `mimalloc-allocator` - Windows

// Platform-optimized memory allocators (enabled via features)
// jemalloc: Linux/macOS x86_64/aarch64 - better multi-threaded performance
// mimalloc: Windows - optimized for Windows, better than MSVC allocator
#[cfg(all(
    feature = "jemalloc",
    not(target_os = "windows"),
    not(target_os = "openbsd"),
    not(target_env = "musl"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[cfg(all(feature = "mimalloc-allocator", target_os = "windows"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// Re-export the main database API
pub use grafeo_engine::{
    AccessMode, Catalog, CatalogError, Config, ConfigError, Direction, DurabilityMode, GrafeoDB,
    Grant, GraphModel, GraphStore, Identity, IndexDefinition, IndexType, Role, Session, Snapshot,
    StatementKind, VERSION,
};

// Re-export what the `Config` methods take, so a configuration needs no other
// crate
#[cfg(feature = "encryption")]
pub use grafeo_common::encryption::KeyChain;
// Derives the master key a `KeyChain` takes from a passphrase
#[cfg(feature = "encryption")]
pub use grafeo_common::encryption::PasswordKeyProvider;
#[cfg(feature = "cdc")]
pub use grafeo_engine::cdc::CdcRetentionConfig;
#[cfg(feature = "encryption")]
pub use grafeo_engine::config::EncryptionConfig;
pub use grafeo_engine::config::StorageFormat;

// Re-export time travel: the retention setting `Config` takes, and the view and
// points in time `GrafeoDB::as_of` works with, in every build.
pub use grafeo_engine::HistoryRetention;
pub use grafeo_engine::{AsOfView, TimePoint};

// Re-export what `GrafeoDB::create_text_index_with` takes
#[cfg(feature = "text-index")]
pub use grafeo_engine::{TextIndexOptions, TokenizerKind};

// Re-export what `hybrid_search` and `HybridSearchOptions` take
#[cfg(feature = "hybrid-search")]
pub use grafeo_engine::FusionMethod;

// Re-export submodules for qualified access (e.g. grafeo::auth::Identity)
pub use grafeo_engine::admin;
pub use grafeo_engine::auth;
#[cfg(feature = "cdc")]
pub use grafeo_engine::cdc;
pub use grafeo_engine::database;
#[cfg(feature = "gql")]
pub use grafeo_engine::import;
pub use grafeo_engine::loader;
// Re-export the syntax `GrafeoDB::load_rdf` reads
#[cfg(feature = "triple-store")]
pub use grafeo_engine::RdfFormat;
pub use grafeo_engine::memory_usage;
pub use grafeo_engine::session;

// Re-export query results
pub use grafeo_engine::database::QueryResult;
pub use grafeo_engine::database::ResultKind;
// The warnings a result carries (`QueryResult::warnings`)
pub use grafeo_engine::database::{QueryWarning, WarningKind};
// The type of each cell (`QueryResult::cell_types`)
pub use grafeo_engine::database::CellTypes;

// Re-export MemoryUsage, ProjectionSpec at top level for convenience
pub use grafeo_engine::MemoryUsage;
pub use grafeo_engine::ProjectionSpec;
// The plan cache's counts (`GrafeoDB::plan_cache_stats`)
pub use grafeo_engine::query::CacheStats;

// Re-export core types - you'll need these for working with IDs and values
pub use grafeo_common::types::{Crs, EdgeId, NodeId, Point, PointError, Value};

// Re-export error types so users don't need to depend on grafeo-common directly
pub use grafeo_common::utils::error::{Error, Result};

/// RDF triples and their terms, as [`Session::insert_triples`],
/// [`Session::delete_triples`], [`Session::insert_rdf_quads`] and
/// [`Session::contains_rdf_quad`] take them.
///
/// ```
/// use grafeo::{Config, GrafeoDB, GraphModel};
/// use grafeo::rdf::{Term, Triple};
///
/// # fn main() -> grafeo::Result<()> {
/// let db = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))?;
/// let session = db.session();
/// let founds = Triple::new(
///     Term::iri("https://example.org/Richard"),
///     Term::iri("https://example.org/founded"),
///     Term::iri("https://example.org/PiedPiper"),
/// );
/// assert_eq!(session.insert_triples(None, vec![founds.clone()])?, 1);
/// assert_eq!(session.delete_triples(None, &[founds])?, 1);
/// # Ok(())
/// # }
/// ```
///
/// # Stability: Experimental
///
/// New in 0.6.4. The types may change with the RDF store.
#[cfg(feature = "triple-store")]
pub mod rdf {
    pub use grafeo_core::graph::rdf::{BlankNode, Iri, Literal, Term, Triple};
}

/// Procedures of one's own: what a procedure implements to be called with
/// `CALL`, registered on a database's configuration with
/// [`Config::with_procedure`] before it opens.
///
/// A registered procedure has a namespace of its own (`myapp.labels`, called
/// as `CALL myapp.labels()`); `grafeo`, `db` and `search` are the built-in
/// procedures'. It is called in every query language, its arguments are
/// checked against its [`ParameterDef`](procedures::ParameterDef)s, it reads
/// the graph through its [`ProcedureContext`](procedures::ProcedureContext) as
/// the calling query sees it, and `CALL grafeo.procedures()` lists it. It only
/// reads the graph: one that declares [`GraphAccess::Writes`](procedures::GraphAccess::Writes)
/// fails the open. It polls a [`Ticker`](procedures::Ticker) in its work loops
/// to stop at the query timeout.
///
/// ```
/// use std::sync::Arc;
///
/// use grafeo::procedures::{
///     AlgorithmResult, ExternalAccess, GraphAccess, ParameterDef, Prepared, Procedure,
///     ProcedureContext, Ticker,
/// };
/// use grafeo::{Config, GrafeoDB, Result, Value};
///
/// /// `myapp.labels`: the labels in use, as `grafeo.labels` lists them.
/// struct Labels;
///
/// impl Procedure for Labels {
///     fn name(&self) -> &str {
///         "myapp.labels"
///     }
///     fn description(&self) -> &str {
///         "Lists the node labels in use"
///     }
///     fn parameters(&self) -> &[ParameterDef] {
///         &[]
///     }
///     fn external_access(&self) -> ExternalAccess {
///         ExternalAccess::None
///     }
///     fn graph_access(&self) -> GraphAccess {
///         GraphAccess::Reads
///     }
///     fn output_columns(&self) -> Vec<String> {
///         vec!["label".into()]
///     }
///     fn compute(&self, ctx: &ProcedureContext<'_>, _: &Prepared) -> Result<AlgorithmResult> {
///         let mut ticker = Ticker::new();
///         let mut labels = Vec::new();
///         for id in ctx.store().node_ids(ctx.view())? {
///             ticker.tick()?;
///             if let Some(node_labels) = ctx.store().node_labels(id, ctx.view())? {
///                 labels.extend(node_labels.iter().map(|label| label.to_string()));
///             }
///         }
///         labels.sort();
///         labels.dedup();
///         let mut result = AlgorithmResult::new(self.output_columns());
///         for label in labels {
///             result.add_row(vec![Value::from(label.as_str())]);
///         }
///         Ok(result)
///     }
/// }
///
/// let db = GrafeoDB::with_config(Config::in_memory().with_procedure(Arc::new(Labels)))?;
/// db.execute("INSERT (:Person {name: 'Alix'}), (:City {name: 'Amsterdam'})")?;
///
/// let labels = db.execute("CALL myapp.labels() YIELD label RETURN label")?;
/// assert_eq!(labels.rows().len(), 2);
///
/// let listed = db.execute(
///     "CALL grafeo.procedures() YIELD name, writes \
///      FILTER name = 'myapp.labels' RETURN writes",
/// )?;
/// assert_eq!(listed.rows()[0][0], Value::Bool(false));
/// # Ok::<(), grafeo::Error>(())
/// ```
///
/// # Stability: Experimental
///
/// The registration and these types may change in a 0.6.x release.
pub mod procedures {
    pub use grafeo_engine::procedures::{
        AlgorithmResult, Domain, ExternalAccess, GraphAccess, ParameterDef, ParameterType,
        Parameters, Prepared, Procedure, ProcedureContext, Ticker, prepare,
    };
}

/// The store contract: what a store of one's own implements to hold a
/// database's graph, for [`GrafeoDB::with_store`] (the read side
/// [`GraphStore`] and the write side
/// [`GraphBackend`](store::GraphBackend)) or [`GrafeoDB::with_read_store`]
/// (the read side only), with the types their methods take. The built-in
/// [`RowGroupStore`](store::RowGroupStore) is a store to delegate to.
///
/// With the `conformance` feature, the `store::conformance_suite!` macro
/// runs the suite the built-in store passes against a store of one's own,
/// one test per case. See <https://grafeo.dev/user-guide/extending/storage-backends/>.
///
/// # Stability: Experimental
///
/// Calling the traits is stable. Implementing them, and the conformance
/// suite, are experimental through 0.6.x: a release may add a required
/// method or a case.
pub mod store {
    #![cfg_attr(
        feature = "vector-index",
        doc = r#"
# Vector indexes are read-only

A vector index the store hands out (`RowGroupStore::get_vector_index`) is read:
a search reads it, and only the store's own writes change it.

```
# #![allow(deprecated, reason = "the store handle is what this shows")]
# use std::sync::Arc;
# use grafeo::{GrafeoDB, NodeId};
# let db = GrafeoDB::new_in_memory();
# db.batch_create_nodes("Doc", "embedding", vec![vec![1.0, 0.0, 0.0]]).unwrap();
# db.create_vector_index("Doc", "embedding", Some(3), Some("cosine"), None, None, None)
#     .unwrap();
# let index = db.store().unwrap().get_vector_index("Doc", "embedding").unwrap();
# let accessor = |_: NodeId| -> Option<Arc<[f32]>> { None };
let _found = index.search(&[1.0, 0.0, 0.0], 1, &accessor);
```

Inserting or removing through it does not compile, on the index or on its HNSW graph:

```compile_fail
# #![allow(deprecated, reason = "the store handle is what this shows")]
# use std::sync::Arc;
# use grafeo::{GrafeoDB, NodeId};
# let db = GrafeoDB::new_in_memory();
# db.batch_create_nodes("Doc", "embedding", vec![vec![1.0, 0.0, 0.0]]).unwrap();
# db.create_vector_index("Doc", "embedding", Some(3), Some("cosine"), None, None, None)
#     .unwrap();
# let index = db.store().unwrap().get_vector_index("Doc", "embedding").unwrap();
# let accessor = |_: NodeId| -> Option<Arc<[f32]>> { None };
index.insert(NodeId::new(9), &[0.0, 1.0, 0.0], &accessor);
```

```compile_fail
# #![allow(deprecated, reason = "the store handle is what this shows")]
# use std::sync::Arc;
# use grafeo::{GrafeoDB, NodeId};
# let db = GrafeoDB::new_in_memory();
# db.batch_create_nodes("Doc", "embedding", vec![vec![1.0, 0.0, 0.0]]).unwrap();
# db.create_vector_index("Doc", "embedding", Some(3), Some("cosine"), None, None, None)
#     .unwrap();
# let index = db.store().unwrap().get_vector_index("Doc", "embedding").unwrap();
# let accessor = |_: NodeId| -> Option<Arc<[f32]>> { None };
index.remove(NodeId::new(0), &accessor);
```

```compile_fail
# #![allow(deprecated, reason = "the store handle is what this shows")]
# use std::sync::Arc;
# use grafeo::{GrafeoDB, NodeId};
# let db = GrafeoDB::new_in_memory();
# db.batch_create_nodes("Doc", "embedding", vec![vec![1.0, 0.0, 0.0]]).unwrap();
# db.create_vector_index("Doc", "embedding", Some(3), Some("cosine"), None, None, None)
#     .unwrap();
# let index = db.store().unwrap().get_vector_index("Doc", "embedding").unwrap();
# let accessor = |_: NodeId| -> Option<Arc<[f32]>> { None };
index.hnsw().insert(NodeId::new(9), &[0.0, 1.0, 0.0], &accessor);
```

```compile_fail
# #![allow(deprecated, reason = "the store handle is what this shows")]
# use std::sync::Arc;
# use grafeo::{GrafeoDB, NodeId};
# let db = GrafeoDB::new_in_memory();
# db.batch_create_nodes("Doc", "embedding", vec![vec![1.0, 0.0, 0.0]]).unwrap();
# db.create_vector_index("Doc", "embedding", Some(3), Some("cosine"), None, None, None)
#     .unwrap();
# let index = db.store().unwrap().get_vector_index("Doc", "embedding").unwrap();
# let accessor = |_: NodeId| -> Option<Arc<[f32]>> { None };
index.hnsw().remove(NodeId::new(0), &accessor);
```
"#
    )]

    pub use grafeo_common::change::{
        Before, Change, ChangeMark, DataOp, Entity, Labels, PendingVersion, Properties,
    };
    pub use grafeo_common::types::{
        ArcStr, EdgeId, EpochId, NodeId, PropertyKey, ReadView, TransactionId, Value,
    };
    pub use grafeo_common::utils::error::{Error, Result};
    pub use grafeo_core::graph::apply::{Applied, ApplyError, Writer};
    pub use grafeo_core::graph::lpg::{Edge, Node};
    pub use grafeo_core::graph::rowgroup::RowGroupStore;
    pub use grafeo_core::graph::{BackendTransaction, Direction, GraphBackend, GraphStore};
    pub use grafeo_core::statistics::Statistics;

    #[cfg(feature = "conformance")]
    pub use grafeo_core::conformance_suite;
    #[cfg(feature = "conformance")]
    pub use grafeo_core::graph::conformance::{KnownGap, Store, run_named};
}
