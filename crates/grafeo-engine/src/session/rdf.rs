//! RDF-specific session methods.
//!
//! This module consolidates all RDF functionality from the session layer.
//! The entire module is gated behind `#[cfg(feature = "triple-store")]` in the parent.
//! The methods that run SPARQL and GraphQL queries on the RDF store are in
//! the `query` submodule, which only a build with one of those languages
//! has: the triple store adds the store, a language adds the queries over it.

use grafeo_core::graph::GraphBackend;
use grafeo_core::graph::GraphStore;
use grafeo_core::graph::rdf::RdfStore;
use grafeo_core::graph::rowgroup::RowGroupStore;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use super::SessionConfig;
use super::SessionInner;

#[cfg(rdf_language)]
mod query;

impl SessionInner {
    /// Creates a session that reads and writes `store` and `rdf_store`.
    pub(crate) fn with_rdf_store(
        store: Arc<RowGroupStore>,
        rdf_store: Arc<RdfStore>,
        cfg: SessionConfig,
    ) -> Self {
        let graph_store = Arc::clone(&store) as Arc<dyn GraphStore>;
        let graph_store_mut = Some(Arc::clone(&store) as Arc<dyn GraphBackend>);
        Self {
            stores: super::GraphStores {
                root: Some(store),
                graph_store,
                graph_store_mut,
                pending_graphs: Arc::default(),
            },
            catalog: cfg.catalog,
            rdf_store,
            transaction_manager: cfg.transaction_manager,
            session_plans: crate::query::cache::SessionPlans::new(Arc::clone(&cfg.query_cache)),
            query_cache: cfg.query_cache,
            #[cfg(feature = "gql")]
            slots: cfg.slots,
            current_transaction: parking_lot::Mutex::new(None),
            transaction_started: parking_lot::Mutex::new(grafeo_common::types::Timestamp::now()),
            read_only_tx: parking_lot::Mutex::new(cfg.read_only),
            db_read_only: cfg.read_only,
            identity: Arc::new(cfg.identity),
            auto_commit: true,
            #[cfg(query_language)]
            plan_options: super::PlanOptions {
                #[cfg(lpg_language)]
                factorized_execution: cfg.factorized_execution,
                shuffle_unordered: cfg.shuffle_unordered,
                rules: crate::query::optimizer::PlannerRules::all(),
                path_search_budget: cfg.path_search_budget,
                parse_limits: cfg.parse_limits,
                #[cfg(lpg_language)]
                path_expansion_limit: cfg.path_expansion_limit,
            },
            graph_model: cfg.graph_model,
            #[cfg(query_language)]
            query_timeout: cfg.query_timeout,
            max_property_size: cfg.max_property_size,
            #[cfg(any(lpg_language, rdf_language))]
            buffer_manager: cfg.buffer_manager,
            #[cfg(feature = "spill")]
            spill_account: cfg.spill_account,
            #[cfg(any(lpg_language, rdf_language))]
            query_memory_limit: cfg.query_memory_limit,
            commit_counter: cfg.commit_counter,
            gc_interval: cfg.gc_interval,
            active_streams: Arc::new(AtomicUsize::new(0)),
            ended: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "wal")]
            wal: None,
            #[cfg(feature = "cdc")]
            cdc_log: Arc::new(crate::cdc::CdcLog::new()),
            #[cfg(feature = "cdc")]
            records_cdc: false,
            current_graph: parking_lot::Mutex::new(None),
            statement_graph: parking_lot::Mutex::new(None),
            current_schema: parking_lot::Mutex::new(None),
            home_schema: None,
            home_graph: None,
            time_zone: parking_lot::Mutex::new(None),
            session_params: parking_lot::Mutex::new(std::collections::HashMap::new()),
            viewing_epoch_override: parking_lot::Mutex::new(None),
            savepoints: parking_lot::Mutex::new(Vec::new()),
            statement_marks: std::sync::atomic::AtomicUsize::new(0),
            running_statements: std::sync::atomic::AtomicUsize::new(0),
            explicit_transaction: std::sync::atomic::AtomicBool::new(false),
            limit_notice: parking_lot::Mutex::new(None),
            failed: parking_lot::Mutex::new(None),
            rules_at_begin: std::sync::atomic::AtomicU64::new(0),
            pending_schema: parking_lot::Mutex::new(None),
            transaction_nesting_depth: parking_lot::Mutex::new(0),
            last_commit_epoch: parking_lot::Mutex::new(None),
            transaction_statements: super::TransactionStatements::Allowed,
            changes: parking_lot::Mutex::new(None),
            #[cfg(feature = "metrics")]
            metrics: None,
            #[cfg(feature = "metrics")]
            tx_start_time: parking_lot::Mutex::new(None),
            #[cfg(lpg_language)]
            projections: cfg.projections,
            #[cfg(feature = "testing-warning-probe")]
            warning_probe: parking_lot::Mutex::new(None),
        }
    }
}
