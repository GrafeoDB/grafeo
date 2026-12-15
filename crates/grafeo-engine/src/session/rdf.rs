//! RDF-specific session methods.
//!
//! This module consolidates all RDF functionality from the session layer.
//! The entire module is gated behind `#[cfg(feature = "triple-store")]` in the parent.
//! The methods that run SPARQL and GraphQL queries on the RDF store are in
//! the `query` submodule, which only a build with one of those languages
//! has: the triple store adds the store and the writes of triples by value, a
//! language adds the queries over it.

use grafeo_common::utils::error::{Error, Result};
use grafeo_core::graph::GraphBackend;
use grafeo_core::graph::GraphStore;
use grafeo_core::graph::rdf::{RdfStore, Triple};
use grafeo_core::graph::rowgroup::RowGroupStore;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use super::Session;
use super::SessionConfig;
use super::SessionInner;
use crate::database::rdf_ops::check_triples;
use crate::query::executor::convert_operator_error;
use crate::transaction::RdfWriter;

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
            #[cfg(query_language)]
            procedures: cfg.procedures,
            #[cfg(feature = "testing-warning-probe")]
            warning_probe: parking_lot::Mutex::new(None),
        }
    }

    /// The RDF view a statement reads at: its transaction's snapshot (built
    /// at the transaction's first RDF statement and kept with its changes),
    /// or, outside a transaction, the published epoch, read inside the
    /// statement's pin (see `in_statement_transaction`), so no entry above
    /// it is pruned while the statement runs.
    ///
    /// # Errors
    ///
    /// While the session has a viewing epoch set: RDF data keeps no
    /// history, so a read at an earlier epoch is refused rather than read
    /// at the present.
    ///
    /// In a transaction, the read at its snapshot comes with the view, to hold while the view
    /// is read: `GRAFEO-T012` once the snapshot expired.
    pub(crate) fn rdf_view(
        &self,
    ) -> Result<(
        grafeo_core::graph::rdf::RdfView,
        Option<crate::transaction::SnapshotRead>,
    )> {
        if self.viewing_epoch().is_some() {
            return Err(grafeo_common::utils::error::QueryError::unsupported(
                "RDF data keeps no history: a SPARQL or RDF read cannot run at a viewing epoch; \
                 clear it with set_viewing_epoch(None) first",
            )
            .into());
        }
        if let Some(changes) = self.changes.lock().clone() {
            // Before the view: an expired snapshot fails with its own error, never as a view
            // of an epoch the overlay no longer keeps.
            let read = match *self.current_transaction.lock() {
                Some(transaction_id) => self.transaction_manager.read_in(transaction_id)?,
                None => None,
            };
            return Ok((changes.rdf_view(&self.rdf_store)?, read));
        }
        let view = self
            .rdf_store
            .view_at(self.transaction_manager.current_epoch())
            .map_err(|error| Error::Internal(error.to_string()))?;
        Ok((view, None))
    }

    /// The writer of the session's open transaction, through which an RDF
    /// update records its triples and graph operations and a read sees them;
    /// `None` without one. With `expands_copies` (a transaction the session
    /// opened, which later statements read), a `COPY`, `MOVE` or `ADD` is
    /// recorded as what it read.
    fn rdf_writer(&self, expands_copies: bool) -> Result<Option<RdfWriter>> {
        let Some(changes) = self.changes.lock().clone() else {
            return Ok(None);
        };
        let writer = RdfWriter::new(
            Arc::clone(&self.rdf_store),
            changes,
            Arc::clone(&self.transaction_manager),
        )?;
        Ok(Some(if expands_copies {
            writer.expanding_copies()
        } else {
            writer
        }))
    }

    /// Records the insert (`insert`) or the delete of each of `triples` in
    /// `graph` (`None` for the default graph), as one statement: in the open
    /// transaction, or in one of its own when none is open. Returns how many
    /// triples it inserted or deleted, as the transaction sees the graph.
    ///
    /// Every triple is checked before any is recorded; a failure records
    /// nothing of the call, and an open transaction keeps its earlier
    /// statements and goes on.
    ///
    /// # Errors
    ///
    /// When a triple is no RDF triple, when an inserted literal's language tag
    /// is no tag, when the session may not write (see `check_writable`), and the
    /// errors of a statement and of its commit.
    pub(crate) fn write_triples(
        &self,
        graph: Option<&str>,
        triples: &[Triple],
        insert: bool,
    ) -> Result<usize> {
        check_triples(triples, "written")?;
        // A language tag has no escape in a document: an export could not write a malformed one.
        if insert
            && let Some(tag) = triples
                .iter()
                .filter_map(|triple| triple.object().as_literal()?.language())
                .find(|tag| !grafeo_common::types::rdf::is_language_tag(tag))
        {
            return Err(Error::InvalidValue(format!(
                "the language tag {tag:?} is no tag (letters, then parts of letters and digits \
                 after a '-'); nothing was written"
            )));
        }
        self.check_writable()?;
        self.check_reads_the_present()?;
        let written = self.in_statement_transaction(true, || {
            // Held while the writer reads the store (see `rdf_view`).
            let (_view, _read) = self.rdf_view()?;
            let writer = self.rdf_writer(false)?.ok_or_else(|| {
                Error::Internal("an RDF write runs in a transaction, and none is open".to_string())
            })?;
            let mut written = 0;
            for triple in triples {
                let changed = if insert {
                    // Without the term ids it has when it was read from a store: they may be
                    // another database's, where they name other terms.
                    let (subject, predicate, object) = triple.clone().into_parts();
                    writer.insert(graph, Triple::new_unchecked(subject, predicate, object))
                } else {
                    writer.delete(graph, triple)
                }
                .map_err(convert_operator_error)?;
                written += usize::from(changed);
            }
            Ok(written)
        });
        // The notice of a commit of its own that crossed the limit: no result shows it (the
        // call returns a count), as for the direct writes; `tracing` has it.
        self.limit_notice.lock().take();
        written
    }
}

// The session's public methods: each reaches the session's slot for its call (#712).
impl Session {
    /// Inserts `triples` into `graph` (`None` for the default graph, or the
    /// IRI of a named graph) by value, as one statement: in the open
    /// transaction, whose later statements read them and whose commit applies
    /// them, or in a transaction of its own that commits them when none is
    /// open. Blank nodes keep the labels they are given. Returns how many
    /// triples are new, as the transaction sees the graph: a triple it already
    /// holds, or a second copy in `triples`, counts zero.
    ///
    /// A blank node's label is its identity in the dataset: the same label
    /// names the same node in a later call, where SPARQL's `INSERT DATA` gives
    /// a label a new node. `triples` is collected before the statement starts,
    /// so the call holds all of them in memory at once.
    ///
    /// As with a SPARQL update, the commit logs the transaction's writes as one
    /// WAL group and reports one change event per triple it changed; a
    /// rollback, also to a savepoint, drops them.
    ///
    /// # Errors
    ///
    /// When a triple is no RDF triple (a literal subject, or a predicate that
    /// is not an IRI), when a literal's language tag is malformed (a tag is
    /// letters, then parts of letters and digits after a `-`, as `en-GB`), when
    /// the session may not write, and when the commit of a transaction of its
    /// own fails. Nothing
    /// of the call is recorded then; an open transaction keeps its earlier
    /// statements.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.4. The term and triple types may change with the RDF store.
    pub fn insert_triples(
        &self,
        graph: Option<&str>,
        triples: impl IntoIterator<Item = Triple>,
    ) -> Result<usize> {
        let triples: Vec<Triple> = triples.into_iter().collect();
        self.inner()?.write_triples(graph, &triples, true)
    }

    /// Deletes `triples` from `graph` (`None` for the default graph, or the
    /// IRI of a named graph) by value, as
    /// [`insert_triples`](Self::insert_triples) inserts them: a blank node
    /// matches the stored one of the same label. Returns how many triples
    /// were there to delete, as the transaction sees the graph: a missing
    /// triple, or a second copy in `triples`, counts zero.
    ///
    /// # Errors
    ///
    /// As for [`insert_triples`](Self::insert_triples), except that it takes
    /// any term.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.4. The term and triple types may change with the RDF store.
    pub fn delete_triples(&self, graph: Option<&str>, triples: &[Triple]) -> Result<usize> {
        self.inner()?.write_triples(graph, triples, false)
    }
}
