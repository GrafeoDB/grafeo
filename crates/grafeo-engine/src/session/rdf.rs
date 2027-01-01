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
    /// Records the insert (`insert`) or the delete of each `(graph, triple)`
    /// quad (`None` for the default graph), as one statement: in the open
    /// transaction, or in one of its own when none is open. Returns how many
    /// triples it inserted or deleted, as the transaction sees each graph.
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
    fn write_quads<'a, I>(&self, quads: I, insert: bool) -> Result<usize>
    where
        I: IntoIterator<Item = (Option<&'a str>, &'a Triple)> + Clone,
    {
        for (_, triple) in quads.clone() {
            check_triples(std::slice::from_ref(triple), "written")?;
        }
        // A language tag has no escape in a document: an export could not write a malformed one.
        if insert
            && let Some(tag) = quads
                .clone()
                .into_iter()
                .filter_map(|(_, triple)| triple.object().as_literal()?.language())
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
            for (graph, triple) in quads {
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
        self.write_quads(triples.iter().map(|triple| (graph, triple)), insert)
    }

    /// Inserts `(graph, triple)` quads into the session's active transaction
    /// (or an implicit single-statement transaction in auto-commit mode),
    /// returning the count of newly inserted quads.
    pub(super) fn insert_rdf_quads<I, G>(&self, quads: I) -> Result<usize>
    where
        I: IntoIterator<Item = (Option<G>, Triple)>,
        G: AsRef<str>,
    {
        let quads: Vec<(Option<G>, Triple)> = quads.into_iter().collect();
        self.write_quads(
            quads
                .iter()
                .map(|(graph, triple)| (graph.as_ref().map(AsRef::as_ref), triple)),
            true,
        )
    }

    /// Reports whether `triple` is visible in `graph` (`None` for the default
    /// graph) at the session's current transaction snapshot (including its
    /// uncommitted writes) or the latest committed epoch outside a transaction.
    pub(super) fn contains_rdf_quad(&self, graph: Option<&str>, triple: &Triple) -> Result<bool> {
        self.in_statement_transaction(false, || {
            // Held while the writer or store reads the snapshot (see `rdf_view`).
            let (view, _read) = self.rdf_view()?;
            if let Some(writer) = self.rdf_writer(false)? {
                return Ok(writer.sees(graph, triple));
            }
            Ok(match graph {
                None => self.rdf_store.contains(&view, triple),
                Some(name) => self
                    .rdf_store
                    .graph_at(&view, name)
                    .is_some_and(|named| named.contains(&view, triple)),
            })
        })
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

    /// Inserts RDF quads (`(graph_name, triple)`, where `None` targets the
    /// default graph) by value, as one statement, following the same validation
    /// and transaction rules as [`insert_triples`](Self::insert_triples).
    ///
    /// Inside an explicit transaction ([`begin_transaction`](Self::begin_transaction)),
    /// the inserts remain uncommitted until [`commit`](Self::commit) and are
    /// discarded on [`rollback`](Self::rollback). Outside an explicit
    /// transaction, they commit atomically as a single statement transaction.
    ///
    /// Returns the number of quads that were newly added.
    ///
    /// # Errors
    ///
    /// As for [`insert_triples`](Self::insert_triples): when a triple is no
    /// RDF triple, when a literal's language tag is malformed, when a named
    /// graph name is empty, when the session may not write, or when the
    /// transaction cannot record or commit the writes. Nothing of the call is
    /// recorded on failure; an open transaction keeps its earlier statements.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.6. The term and triple types may change with the RDF store.
    pub fn insert_rdf_quads<I, G>(&self, quads: I) -> Result<usize>
    where
        I: IntoIterator<Item = (Option<G>, Triple)>,
        G: AsRef<str>,
    {
        self.inner()?.insert_rdf_quads(quads)
    }

    /// Checks whether `triple` is present in `graph` (`None` for the default
    /// graph) as seen by this session (including uncommitted writes in an open
    /// transaction).
    ///
    /// # Errors
    ///
    /// Returns an error if the session is closed, has a historical viewing
    /// epoch set, or its transaction snapshot has expired.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.6. The term and triple types may change with the RDF store.
    pub fn contains_rdf_quad(&self, graph: Option<&str>, triple: &Triple) -> Result<bool> {
        self.inner()?.contains_rdf_quad(graph, triple)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Config, GrafeoDB, GraphModel};
    use grafeo_common::utils::error::Error;
    use grafeo_core::graph::rdf::{LatestUse, RdfView, Term, Triple};

    fn sample_triple(subject: &str, object: &str) -> Triple {
        Triple::new(
            Term::iri(subject),
            Term::iri("urn:test:p"),
            Term::literal(object),
        )
    }

    #[test]
    fn session_insert_rdf_quads_commit_rollback_and_isolation() {
        let db = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))
            .expect("create RDF db");
        let mut writer = db.session();
        let reader = db.session();

        let t1 = sample_triple("urn:test:s1", "one");
        let t2 = sample_triple("urn:test:s2", "two");
        let t_default = sample_triple("urn:test:s0", "zero");

        // Rollback discards staged named-graph writes.
        writer.begin_transaction().expect("begin rollback tx");
        let inserted = writer
            .insert_rdf_quads([(Some("urn:graph:a"), t1.clone())])
            .expect("stage quad");
        assert_eq!(inserted, 1);
        assert!(
            writer
                .contains_rdf_quad(Some("urn:graph:a"), &t1)
                .expect("writer sees uncommitted")
        );
        assert!(
            !reader
                .contains_rdf_quad(Some("urn:graph:a"), &t1)
                .expect("reader isolated before commit")
        );
        writer.rollback().expect("rollback tx");
        assert!(
            !writer
                .contains_rdf_quad(Some("urn:graph:a"), &t1)
                .expect("absent after rollback")
        );

        // Commit publishes across default and named graphs atomically and deduplicates.
        writer.begin_transaction().expect("begin commit tx");
        let inserted = writer
            .insert_rdf_quads([
                (None, t_default.clone()),
                (Some("urn:graph:a"), t1.clone()),
                (Some("urn:graph:a"), t1.clone()),
                (Some("urn:graph:b"), t2.clone()),
            ])
            .expect("stage commit quads");
        assert_eq!(inserted, 3);
        writer.commit().expect("commit tx");

        assert!(
            reader
                .contains_rdf_quad(None, &t_default)
                .expect("present in default graph")
        );
        assert!(
            reader
                .contains_rdf_quad(Some("urn:graph:a"), &t1)
                .expect("present in graph a")
        );
        assert!(
            !reader
                .contains_rdf_quad(Some("urn:graph:b"), &t1)
                .expect("isolated from graph b")
        );
        assert!(
            reader
                .contains_rdf_quad(Some("urn:graph:b"), &t2)
                .expect("present in graph b")
        );

        // Uncommitted delete is reflected in contains_rdf_quad inside the transaction.
        writer.begin_transaction().expect("begin delete tx");
        assert_eq!(
            writer
                .delete_triples(Some("urn:graph:a"), std::slice::from_ref(&t1))
                .expect("delete triple"),
            1
        );
        assert!(
            !writer
                .contains_rdf_quad(Some("urn:graph:a"), &t1)
                .expect("writer sees uncommitted delete")
        );
        assert!(
            reader
                .contains_rdf_quad(Some("urn:graph:a"), &t1)
                .expect("reader still sees committed quad")
        );
        writer.rollback().expect("rollback delete tx");
    }

    #[test]
    fn session_insert_rdf_quads_refuses_invalid_triples_and_language_tags() {
        let valid = sample_triple("urn:test:valid", "ok");
        let kept = sample_triple("urn:test:kept", "before");
        let after = sample_triple("urn:test:after", "after");

        let refused_triples = [
            (
                "literal subject",
                Triple::new_unchecked(
                    Term::literal("not-an-iri"),
                    Term::iri("urn:test:p"),
                    Term::iri("urn:test:o"),
                ),
            ),
            (
                "blank node predicate",
                Triple::new_unchecked(
                    Term::iri("urn:test:s"),
                    Term::blank("b0"),
                    Term::iri("urn:test:o"),
                ),
            ),
            (
                "literal predicate",
                Triple::new_unchecked(
                    Term::iri("urn:test:s"),
                    Term::literal("pred"),
                    Term::iri("urn:test:o"),
                ),
            ),
            (
                "malformed language tag",
                Triple::new(
                    Term::iri("urn:test:s"),
                    Term::iri("urn:test:p"),
                    Term::lang_literal("hello", "en_GB"),
                ),
            ),
            (
                "empty language tag",
                Triple::new(
                    Term::iri("urn:test:s"),
                    Term::iri("urn:test:p"),
                    Term::lang_literal("hello", ""),
                ),
            ),
        ];

        for (label, invalid) in refused_triples {
            for in_tx in [false, true] {
                let db =
                    GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))
                        .expect("create RDF db");
                let mut session = db.session();
                if in_tx {
                    session.begin_transaction().expect("begin tx");
                    assert_eq!(
                        session
                            .insert_rdf_quads([(Some("urn:graph:kept"), kept.clone())])
                            .expect("stage kept"),
                        1
                    );
                }

                // Invalid triple after a valid quad in another graph fails the whole call.
                let err = session
                    .insert_rdf_quads([
                        (Some("urn:graph:a"), valid.clone()),
                        (Some("urn:graph:b"), invalid.clone()),
                    ])
                    .expect_err(&format!("{label} (in_tx={in_tx}) must be refused"));
                assert!(
                    matches!(err, Error::InvalidValue(_)),
                    "{label} (in_tx={in_tx}): unexpected error {err:?}"
                );
                assert!(
                    err.to_string().contains("nothing was written"),
                    "{label} (in_tx={in_tx}): {err}"
                );
                assert!(
                    !session
                        .contains_rdf_quad(Some("urn:graph:a"), &valid)
                        .expect("valid sibling quad must not be written"),
                    "{label} (in_tx={in_tx}): sibling quad leaked"
                );

                if in_tx {
                    // Open transaction stays alive and keeps earlier writes.
                    assert!(
                        session
                            .contains_rdf_quad(Some("urn:graph:kept"), &kept)
                            .expect("earlier quad preserved")
                    );
                    assert_eq!(
                        session
                            .insert_rdf_quads([(Some("urn:graph:after"), after.clone())])
                            .expect("later statement succeeds"),
                        1
                    );
                    session.commit().expect("commit surviving tx");
                    assert!(
                        session
                            .contains_rdf_quad(Some("urn:graph:kept"), &kept)
                            .expect("kept committed")
                    );
                    assert!(
                        session
                            .contains_rdf_quad(Some("urn:graph:after"), &after)
                            .expect("after committed")
                    );
                }
            }
        }
    }

    #[test]
    fn session_insert_rdf_quads_refuses_empty_graph_readonly_and_viewing_epoch() {
        let db = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))
            .expect("create RDF db");
        let valid = sample_triple("urn:test:s1", "one");
        let other = sample_triple("urn:test:s2", "two");

        // Empty named graph name fails the whole statement without leaking earlier quads.
        let mut session = db.session();
        session.begin_transaction().expect("begin tx");
        assert!(
            session
                .insert_rdf_quads([(Some("urn:graph:a"), valid.clone()), (Some(""), other)])
                .is_err()
        );
        assert!(
            !session
                .contains_rdf_quad(Some("urn:graph:a"), &valid)
                .expect("statement savepoint undid sibling quad")
        );
        session.rollback().expect("rollback tx");

        // Read-only session refuses writes.
        let ro = db.session_with_role(crate::auth::Role::ReadOnly);
        assert!(
            ro.insert_rdf_quads([(None::<&str>, valid.clone())])
                .is_err()
        );

        // Viewing epoch refuses both insert_rdf_quads and contains_rdf_quad.
        let historical = db.session();
        historical.set_viewing_epoch(db.current_epoch());
        assert!(
            historical
                .insert_rdf_quads([(None::<&str>, valid.clone())])
                .is_err()
        );
        assert!(historical.contains_rdf_quad(None, &valid).is_err());
    }

    #[test]
    fn session_insert_rdf_quads_strips_foreign_database_term_ids() {
        let db_a = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))
            .expect("create db_a");
        let db_b = GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf))
            .expect("create db_b");

        let from_a = sample_triple("urn:test:alpha", "from-a");
        let unrelated_b = sample_triple("urn:test:beta", "from-b");

        let session_a = db_a.session();
        assert_eq!(
            session_a
                .insert_rdf_quads([(None::<&str>, from_a.clone())])
                .expect("insert into db_a"),
            1
        );
        // Read back the interned Triple carrying db_a's term IDs.
        let interned_from_a: Vec<Triple> = session_a
            .inner()
            .expect("session_a inner")
            .rdf_store
            .triples(&RdfView::latest(LatestUse::Test))
            .into_iter()
            .map(|t| (*t).clone())
            .collect();
        assert_eq!(interned_from_a.len(), 1);

        // Seed db_b with different terms first so the same numeric term IDs name different terms.
        let session_b = db_b.session();
        assert_eq!(
            session_b
                .insert_rdf_quads([(None::<&str>, unrelated_b.clone())])
                .expect("insert into db_b"),
            1
        );

        assert_eq!(
            session_b
                .insert_rdf_quads(
                    interned_from_a
                        .into_iter()
                        .map(|t| (Some("urn:graph:imported"), t))
                )
                .expect("insert foreign-id triple into db_b"),
            1
        );
        assert!(
            session_b
                .contains_rdf_quad(Some("urn:graph:imported"), &from_a)
                .expect("db_b contains exact imported triple by value")
        );
        assert!(
            !session_b
                .contains_rdf_quad(Some("urn:graph:imported"), &unrelated_b)
                .expect("db_b did not alias foreign term ids to unrelated_b")
        );
    }
}
