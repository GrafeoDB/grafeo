//! RDF-specific operations for GrafeoDB.
//!
//! This module consolidates all RDF functionality that was previously scattered
//! across `query.rs`, `crud.rs`, `admin.rs`, and `mod.rs`. The entire module
//! is gated behind `#[cfg(feature = "triple-store")]` in the parent.

use grafeo_core::graph::rdf::RdfView;
use std::sync::Arc;

use grafeo_common::utils::error::Result;
use grafeo_core::graph::rdf::RdfStore;

use super::GrafeoDB;
use super::Open;

/// The syntax of an RDF file (see [`GrafeoDB::load_rdf`]).
///
/// # Stability: Experimental
///
/// New in 0.6.1: more formats may be added. See <https://grafeo.dev/stability/>.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RdfFormat {
    /// Turtle (`.ttl`).
    Turtle,
    /// N-Triples (`.nt`), one triple a line.
    NTriples,
}

impl RdfFormat {
    /// The format of a file by its extension: `.ttl` for Turtle, `.nt` for
    /// N-Triples, in any case.
    #[must_use]
    pub fn of_path(path: &std::path::Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        match extension.as_str() {
            "ttl" => Some(Self::Turtle),
            "nt" => Some(Self::NTriples),
            _ => None,
        }
    }

    /// The format a name gives (`turtle`, `ttl`, `ntriples`, `n-triples`,
    /// `nt`), in any case.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "turtle" | "ttl" => Some(Self::Turtle),
            "ntriples" | "n-triples" | "nt" => Some(Self::NTriples),
            _ => None,
        }
    }
}

// =========================================================================
// Query operations
// =========================================================================

impl Open {
    #[cfg(feature = "sparql")]
    pub(crate) fn execute_sparql(&self, query: &str) -> Result<super::QueryResult> {
        use crate::query::{optimizer::Optimizer, planner::rdf::RdfPlanner, translators::sparql};

        // Parse and translate the SPARQL query to a logical plan
        let logical_plan = sparql::translate(query, &self.config.parse_limits())?;

        // Optimize the plan using RDF-specific statistics
        let optimizer = Optimizer::for_rdf_plan(&self.rdf_store, &logical_plan);
        let optimized_plan = optimizer.optimize(logical_plan)?;

        // An update on a read-only database fails, as in a session.
        if optimized_plan.root.has_mutations() && self.read_only {
            return Err(grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }

        // EXPLAIN: return the physical plan tree without executing
        if optimized_plan.explain {
            let path_budget = self.config.path_search_budget();
            // Planned, not run: the plan reads nothing, and its operators hold
            // nothing, so they take no grants.
            let planner = RdfPlanner::new(
                Arc::clone(&self.rdf_store),
                grafeo_core::graph::rdf::RdfView::latest(
                    grafeo_core::graph::rdf::LatestUse::Statistics,
                ),
            )
            .with_shuffle_unordered(self.config.shuffle_unordered())
            .with_path_search_budget(path_budget);
            let _memory = grafeo_core::execution::enter_operator_memory(
                grafeo_core::execution::StatementMemory::Unbudgeted,
            );
            let (_, entries) = planner.plan_profiled(&optimized_plan)?;
            use crate::query::processor::physical_explain_result;
            return physical_explain_result(&optimized_plan, entries);
        }

        // Everything else runs as in a session: an update in a transaction
        // of its own, which logs it and reports it to change data capture
        // when it commits.
        self.session_unlisted()
            .run_rdf_plan(&optimized_plan, "sparql")
    }

    #[must_use]
    pub(crate) fn rdf_store(&self) -> &Arc<RdfStore> {
        &self.rdf_store
    }

    #[cfg(feature = "testing-statement-injection")]
    #[doc(hidden)]
    #[must_use]
    pub(crate) fn rdf_overlay_len(&self) -> usize {
        // A snapshot restore waits for it, or it for the restore.
        let _read = self.transaction_manager.hold_direct_read();
        self.rdf_store.overlay().len()
    }

    #[cfg(feature = "testing-statement-injection")]
    #[doc(hidden)]
    #[must_use]
    pub(crate) fn rdf_overlay_views_extended(&self) -> u64 {
        self.rdf_store.overlay().views_extended()
    }
}

/// Refuses a triple of `triples` that is no RDF triple; `nothing_was` says what the call did
/// not do (`inserted`).
pub(crate) fn check_triples(
    triples: &[grafeo_core::graph::rdf::Triple],
    nothing_was: &str,
) -> Result<()> {
    match triples.iter().find(|triple| !triple.is_valid()) {
        Some(triple) => Err(grafeo_common::utils::error::Error::InvalidValue(format!(
            "{triple} is no RDF triple: a subject is an IRI or a blank node, a predicate \
             an IRI; nothing was {nothing_was}"
        ))),
        None => Ok(()),
    }
}

// =========================================================================
// CRUD operations
// =========================================================================

impl Open {
    pub(crate) fn batch_insert_rdf(
        &self,
        triples: impl IntoIterator<Item = grafeo_core::graph::rdf::Triple>,
    ) -> Result<usize> {
        // Refused before the iterator is pulled: it may parse or compute the
        // triples, which a refused call should not wait for.
        self.check_import_allowed()?;
        // Collected before commits are held off, for the same reason.
        self.insert_rdf_into(triples.into_iter().collect(), None)
    }

    /// Inserts `triples` into `graph` (`None` for the default graph) as
    /// [`batch_insert_rdf`](Self::batch_insert_rdf) does, once checked.
    fn insert_rdf_into(
        &self,
        triples: Vec<grafeo_core::graph::rdf::Triple>,
        graph: Option<&str>,
    ) -> Result<usize> {
        check_triples(&triples, "inserted")?;
        // Their estimate is reserved first (refused before anything is
        // inserted, after the buffer manager made what room it could), and
        // the store takes it: the inserts grow its count within it.
        let reservation = self.reserve_rdf_insert(&triples)?;
        let held = self.hold_commits_for_import()?;
        if let Some(grant) = reservation {
            match graph.and_then(|name| self.rdf_store.graph_latest(name)) {
                Some(store) => store.adopt_grant(grant),
                None => self.rdf_store.adopt_grant(grant),
            }
        }
        self.insert_triples_streamed(&held, triples, graph)
    }

    /// A grant of what inserting `triples` adds to the RDF store, about
    /// (`RdfStore::insert_bytes_estimate`), or the memory limit's refusal:
    /// it makes room once before it refuses.
    fn reserve_rdf_insert(
        &self,
        triples: &[grafeo_core::graph::rdf::Triple],
    ) -> Result<Option<grafeo_common::memory::buffer::MemoryGrant>> {
        use grafeo_common::memory::buffer::MemoryRegion;

        let Some(manager) = self.rdf_store.memory_manager() else {
            return Ok(None);
        };
        let bytes: usize = triples
            .iter()
            .map(grafeo_core::graph::rdf::RdfStore::insert_bytes_estimate)
            .sum();
        Ok(Some(manager.reserve(bytes, MemoryRegion::GraphStorage)?))
    }

    pub(crate) fn load_rdf(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<RdfFormat>,
    ) -> Result<usize> {
        self.load_rdf_into(path, format, None)
    }

    pub(crate) fn load_rdf_into(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<RdfFormat>,
        graph: Option<&str>,
    ) -> Result<usize> {
        use grafeo_common::utils::error::Error;

        // Refused before the file is read, as every import is.
        self.check_import_allowed()?;
        check_graph_name(graph)?;
        let path = path.as_ref();
        let format = match format {
            Some(format) => format,
            None => RdfFormat::of_path(path).ok_or_else(|| {
                Error::InvalidValue(format!(
                    "cannot tell the RDF format of '{}' from its extension (.ttl, .nt): \
                     name the format",
                    path.display()
                ))
            })?,
        };
        let text = std::fs::read_to_string(path).map_err(|error| {
            Error::InvalidValue(format!("cannot read '{}': {error}", path.display()))
        })?;
        let triples = parse_rdf(&text, format, &format!("'{}'", path.display()))?;
        self.insert_rdf_into(triples, graph)
    }

    pub(crate) fn load_rdf_text(
        &self,
        text: &str,
        format: RdfFormat,
        graph: Option<&str>,
    ) -> Result<usize> {
        // Refused before the text is parsed, as every import is.
        self.check_import_allowed()?;
        check_graph_name(graph)?;
        let triples = parse_rdf(text, format, "the text")?;
        self.insert_rdf_into(triples, graph)
    }

    /// Inserts `triples` into `graph` (`None` for the default RDF graph) as
    /// one bulk write, while the caller holds commits off (`held`): their WAL
    /// records are written as a group that one commit marker closes, then
    /// the triples are inserted, a named graph created when it does not
    /// exist (as replay creates it). Without triples a named graph that does
    /// not exist is created, empty, as `CREATE GRAPH` creates it: logged as
    /// a WAL group of its own, so it is there after a reopen. Returns how
    /// many were new.
    ///
    /// # Errors
    ///
    /// Fails, inserting nothing, when the WAL write of a run of records
    /// fails.
    pub(super) fn insert_triples_streamed(
        &self,
        held: &crate::transaction::CommitsHeld<'_>,
        triples: Vec<grafeo_core::graph::rdf::Triple>,
        graph: Option<&str>,
    ) -> Result<usize> {
        if triples.is_empty() {
            if let Some(name) = graph
                && self.rdf_store.graph_latest(name).is_none()
            {
                crate::database::standalone::commit_rdf(
                    grafeo_common::change::RdfGraphOp::Create {
                        name: name.to_string(),
                    },
                    held,
                    #[cfg(feature = "wal")]
                    self.wal.as_deref(),
                    &self.rdf_store,
                    &self.transaction_manager,
                )?;
            }
            return Ok(0);
        }
        let changes = self.streaming_changes(held, true);
        #[cfg(feature = "wal")]
        let changes = {
            use grafeo_common::storage::log_record::TripleRecord;

            let mut changes = changes;
            // Without a WAL there is nothing to log: the records are not
            // built (each copies its triple's terms).
            let logged = if changes.is_logged() {
                &triples[..]
            } else {
                &[]
            };
            for triple in logged {
                changes.log_triple(
                    graph,
                    &grafeo_common::change::DataOp::InsertTriple {
                        triple: Box::new(TripleRecord::from(triple)),
                    },
                )?;
            }
            changes
        };
        // Commits are held, so no commit is between the published epoch and
        // this one's completion: the next epoch is free, and the triples
        // commit at it once the group is written, published for readers at
        // an earlier snapshot, as a transaction's commit is.
        let epoch = grafeo_common::types::EpochId::new(
            self.transaction_manager.current_epoch().as_u64() + 1,
        );
        changes.commit(Some(epoch))?;
        // One run through the insert core a commit uses, published at the
        // epoch for readers at an earlier snapshot.
        let new = self.rdf_store.apply_load(
            grafeo_core::graph::rdf::ApplyMode::Publish(epoch),
            graph.map(Arc::from),
            triples,
        );
        // A transaction open across the load checks its commit against the
        // load's run, which the published entry holds.
        self.transaction_manager.publish_load(held, epoch, || {
            grafeo_common::testing::commit_hook::run_during_load_writes();
            self.rdf_store
                .overlay()
                .entry_at(epoch)
                .map_or_default(|entry| crate::transaction::writes_of_entry(&entry))
        });
        crate::transaction::prune_rdf_overlay(&self.rdf_store, &self.transaction_manager);
        Ok(new)
    }
}

/// The triples of `text`, RDF in `format`; `source` names it in an error
/// (`'people.ttl'`, `the text`).
fn parse_rdf(
    text: &str,
    format: RdfFormat,
    source: &str,
) -> Result<Vec<grafeo_core::graph::rdf::Triple>> {
    use grafeo_common::utils::error::Error;

    match format {
        RdfFormat::Turtle => grafeo_core::graph::rdf::turtle::TurtleParser::new()
            .parse(text)
            .map_err(|error| Error::InvalidValue(format!("{source} is no Turtle: {error}"))),
        RdfFormat::NTriples => grafeo_core::graph::rdf::parse_ntriples_text(text)
            .map(own_blank_nodes)
            .map_err(|error| Error::InvalidValue(format!("{source} is no N-Triples: {error}"))),
    }
}

/// `triples` with each blank node label given a prefix no other load has: a document scopes its
/// labels (RDF 1.1 Concepts, 3.4), so its blank nodes are new ones on each load, as the Turtle
/// parser makes them.
fn own_blank_nodes(
    triples: Vec<grafeo_core::graph::rdf::Triple>,
) -> Vec<grafeo_core::graph::rdf::Triple> {
    use grafeo_core::graph::rdf::{BlankNode, Term, Triple};

    let blank =
        |triple: &Triple| triple.subject().is_blank_node() || triple.object().is_blank_node();
    if !triples.iter().any(blank) {
        return triples;
    }
    let prefix = BlankNode::fresh_label();
    let own = |term: Term| match term {
        Term::BlankNode(node) => Term::blank(format!("{prefix}_{}", node.id())),
        term => term,
    };
    triples
        .into_iter()
        .map(|triple| {
            let (subject, predicate, object) = triple.into_parts();
            Triple::new_unchecked(own(subject), predicate, own(object))
        })
        .collect()
}

/// Fails for an empty named graph: a graph IRI has text.
fn check_graph_name(graph: Option<&str>) -> Result<()> {
    if graph.is_some_and(str::is_empty) {
        return Err(grafeo_common::utils::error::Error::InvalidValue(
            "the named graph to load into has an empty name: pass its IRI, or none for the \
             default graph"
                .to_string(),
        ));
    }
    Ok(())
}

// =========================================================================
// Admin operations
// =========================================================================

impl Open {
    #[must_use]
    pub(crate) fn rdf_schema(&self) -> crate::admin::SchemaInfo {
        // Pinned at the published epoch: no prune passes a pinned epoch, so
        // the view is there (the newest state is the fallback in name only).
        let pin = self.transaction_manager.pin_read();
        let view = self
            .rdf_store
            .view_at(pin.epoch())
            .unwrap_or_else(|_| RdfView::latest(grafeo_core::graph::rdf::LatestUse::Statistics));

        let predicates = self
            .rdf_store
            .predicates(&view)
            .into_iter()
            .map(|predicate| {
                let count = self
                    .rdf_store
                    .triples_with_predicate(&view, &predicate)
                    .len();
                crate::admin::PredicateInfo {
                    iri: predicate.to_string(),
                    count,
                }
            })
            .collect();
        let mut named_graphs = self.rdf_store.graph_names(&view);
        named_graphs.sort_unstable();
        let subject_count = self.rdf_store.subjects(&view).len();
        let object_count = self.rdf_store.objects(&view).len();
        drop(pin);

        crate::admin::SchemaInfo::Rdf(crate::admin::RdfSchemaInfo {
            predicates,
            named_graphs,
            subject_count,
            object_count,
        })
    }
}

// =========================================================================
// SHACL validation
// =========================================================================

#[cfg(feature = "shacl")]
impl Open {
    pub(crate) fn validate_shacl(
        &self,
        shapes_graph: &str,
    ) -> grafeo_common::utils::error::Result<grafeo_core::graph::rdf::shacl::ValidationReport> {
        let session = self.session();
        session.validate_shacl(shapes_graph)
    }
}

// =========================================================================
// WAL replay helper
// =========================================================================

/// Replays a single RDF WAL record into the RDF store; other records change
/// nothing.
///
/// # Errors
///
/// Returns [`Error::Corruption`](grafeo_common::utils::error::Error::Corruption)
/// naming the record, its graph and the term when a triple's term is not an
/// N-Triples term: replay never drops a triple.
#[cfg(feature = "wal")]
pub(super) fn replay_rdf_wal_record(
    rdf_store: &Arc<RdfStore>,
    record: &grafeo_storage::wal::WalRecord,
) -> Result<()> {
    use grafeo_common::change::RdfGraphOp;
    use grafeo_storage::wal::WalRecord;

    match record {
        WalRecord::InsertRdfTriple {
            subject,
            predicate,
            object,
            graph,
        } => {
            let triple = wal_triple(
                "InsertRdfTriple",
                graph.as_deref(),
                subject,
                predicate,
                object,
            )?;
            rdf_store.insert_into(graph.as_deref(), triple);
        }
        WalRecord::DeleteRdfTriple {
            subject,
            predicate,
            object,
            graph,
        } => {
            let triple = wal_triple(
                "DeleteRdfTriple",
                graph.as_deref(),
                subject,
                predicate,
                object,
            )?;
            rdf_store.remove_from(graph.as_deref(), &triple);
        }
        // The graph operations an earlier release logged as these records
        // (this one logs them as standalone changes): applied as the live
        // operation applies them, an empty name standing for `ALL`, as the
        // statement meant it.
        WalRecord::ClearRdfGraph { graph } => {
            rdf_store.apply_graph_op(&RdfGraphOp::Clear {
                target: logged_target(graph.as_deref()),
            });
        }
        WalRecord::CreateRdfGraph { name } => {
            rdf_store.apply_graph_op(&RdfGraphOp::Create { name: name.clone() });
        }
        WalRecord::DropRdfGraph { name } => {
            rdf_store.apply_graph_op(&RdfGraphOp::Drop {
                target: logged_target(name.as_deref()),
            });
        }
        _ => {}
    }
    Ok(())
}

/// The graphs a logged `CLEAR` or `DROP` names: `None` for the default
/// graph, the empty name for `ALL`.
#[cfg(feature = "wal")]
fn logged_target(graph: Option<&str>) -> grafeo_common::storage::log_record::RdfGraphTarget {
    use grafeo_common::storage::log_record::RdfGraphTarget;

    match graph {
        None => RdfGraphTarget::Default,
        Some("") => RdfGraphTarget::All,
        Some(name) => RdfGraphTarget::Named(name.to_string()),
    }
}

/// The triple of an RDF WAL record of kind `record` in `graph`, its terms
/// read from their N-Triples strings as the live statement wrote them.
#[cfg(feature = "wal")]
fn wal_triple(
    record: &str,
    graph: Option<&str>,
    subject: &str,
    predicate: &str,
    object: &str,
) -> Result<grafeo_core::graph::rdf::Triple> {
    use grafeo_common::utils::error::Error;
    use grafeo_core::graph::rdf::{Term, Triple};

    let term = |text: &str, role: &str| {
        Term::from_ntriples(text).map_err(|error| {
            let graph = graph.map_or_else(
                || "the default graph".to_string(),
                |name| format!("graph {name:?}"),
            );
            Error::corruption(format!("WAL record {record} in {graph}, {role}: {error}"))
        })
    };
    // Unchecked: the store holds what the statement gave it, as it was
    // written.
    Ok(Triple::new_unchecked(
        term(subject, "subject")?,
        term(predicate, "predicate")?,
        term(object, "object")?,
    ))
}

#[cfg(all(test, feature = "wal"))]
mod tests {
    use std::sync::Arc;

    use grafeo_core::graph::rdf::{RdfStore, Term, Triple};
    use grafeo_storage::wal::WalRecord;

    use super::replay_rdf_wal_record;

    fn insert(subject: &str, object: &str, graph: Option<&str>) -> WalRecord {
        WalRecord::InsertRdfTriple {
            subject: subject.to_string(),
            predicate: "<http://example.org/name>".to_string(),
            object: object.to_string(),
            graph: graph.map(str::to_string),
        }
    }

    #[test]
    fn replay_keeps_non_ascii_terms_and_whitespace() {
        let store = Arc::new(RdfStore::new());
        let terms = [
            Term::literal("Kraków"),
            Term::lang_literal("阿姆斯特丹", "zh"),
            Term::literal("🚲 naar Amsterdam"),
            Term::typed_literal("Ámsterdam", "http://example.org/stad"),
            Term::blank("b0 "),
        ];
        for term in &terms {
            for graph in [None, Some("http://example.org/Kraków")] {
                let record = insert("_:gus ", &term.to_string(), graph);
                replay_rdf_wal_record(&store, &record).unwrap();
            }
        }
        let named = store.graph_latest("http://example.org/Kraków").unwrap();
        for term in terms {
            let triple = Triple::new(
                Term::blank("gus "),
                Term::iri("http://example.org/name"),
                term,
            );
            assert!(
                store.contains(
                    &grafeo_core::graph::rdf::RdfView::latest(
                        grafeo_core::graph::rdf::LatestUse::Test
                    ),
                    &triple
                ),
                "{triple}"
            );
            assert!(
                named.contains(
                    &grafeo_core::graph::rdf::RdfView::latest(
                        grafeo_core::graph::rdf::LatestUse::Test
                    ),
                    &triple
                ),
                "{triple}"
            );
        }
        assert_eq!(store.len(), 5);

        let delete = WalRecord::DeleteRdfTriple {
            subject: "_:gus ".to_string(),
            predicate: "<http://example.org/name>".to_string(),
            object: Term::literal("Kraków").to_string(),
            graph: None,
        };
        replay_rdf_wal_record(&store, &delete).unwrap();
        assert_eq!(store.len(), 4, "the delete found the non-ASCII literal");
    }

    #[test]
    fn a_record_whose_term_does_not_parse_fails_the_replay() {
        let store = Arc::new(RdfStore::new());
        let record = insert(
            "<http://example.org/alix>",
            "<<not a term",
            Some("http://example.org/g"),
        );
        let error = replay_rdf_wal_record(&store, &record)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("WAL record InsertRdfTriple in graph \"http://example.org/g\", object")
                && error.contains("<<not a term"),
            "{error}"
        );
        let delete = WalRecord::DeleteRdfTriple {
            subject: "Alix".to_string(),
            predicate: "<http://example.org/name>".to_string(),
            object: "\"Alix\"".to_string(),
            graph: None,
        };
        let error = replay_rdf_wal_record(&store, &delete)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("WAL record DeleteRdfTriple in the default graph, subject"),
            "{error}"
        );
    }
}

// The database's public methods: each reaches the open state for its call (#712).
impl GrafeoDB {
    /// Executes a SPARQL query and returns the result.
    ///
    /// SPARQL queries operate on the RDF triple store.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails; for an update, also on a
    /// read-only database, after `close()`, and after
    /// a commit that did not complete.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let result = db.execute_sparql("SELECT ?s ?p ?o WHERE { ?s ?p ?o }")?;
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "sparql")]
    pub fn execute_sparql(&self, query: &str) -> Result<super::QueryResult> {
        self.live()?.execute_sparql(query)
    }

    /// Returns the RDF store.
    ///
    /// Writes through it bypass transactions, the log, change data capture
    /// and the snapshots readers hold: a query that runs meanwhile can see
    /// half of one. Reads through it read the newest state, not a snapshot.
    ///
    /// Since 0.6.4 it returns an owned handle, and after `close()` an empty one: holding it keeps
    /// that part of the database alive past `close()`.
    #[deprecated(
        since = "0.6.3",
        note = "writes through the RDF store bypass transactions, snapshots and the log; write in a session or transaction with SPARQL updates, `Session::insert_triples` and `Session::delete_triples`, or with `batch_insert_rdf`; read with SPARQL in a session. Removed in 0.7.0"
    )]
    #[must_use]
    pub fn rdf_store(&self) -> Arc<RdfStore> {
        self.live_if().map_or_else(
            || Arc::new(RdfStore::new()),
            |open| Arc::clone(open.rdf_store()),
        )
    }

    /// How many overlay entries the RDF store keeps for readers at earlier
    /// snapshots: 0 once every commit finished with no reader open. After `close()` it returns 0;
    /// it returns a `Result` from 0.7.0.
    #[cfg(feature = "testing-statement-injection")]
    #[doc(hidden)]
    #[must_use]
    pub fn rdf_overlay_len(&self) -> usize {
        self.live_if()
            .map_or_else(Default::default, |open| open.rdf_overlay_len())
    }

    /// How many times an RDF view worked out the commits after its
    /// snapshot: 0 while every reader takes the fast path. After `close()` it returns 0; it returns
    /// a `Result` from 0.7.0.
    #[cfg(feature = "testing-statement-injection")]
    #[doc(hidden)]
    #[must_use]
    pub fn rdf_overlay_views_extended(&self) -> u64 {
        self.live_if()
            .map_or_else(Default::default, |open| open.rdf_overlay_views_extended())
    }

    /// Batch-inserts RDF triples into the RDF store.
    ///
    /// Delegates to `RdfStore::batch_insert`, which acquires each index lock
    /// once for the entire batch. Duplicates are silently skipped.
    ///
    /// Returns the number of triples that were newly inserted.
    ///
    /// The insert is one bulk write: its triples are written to the WAL as it
    /// goes, closed by one commit marker, and inserted once the marker is
    /// written, so after a crash the database holds all of them or none, and
    /// once the call returns they survive a crash. It reports no change data
    /// capture events.
    ///
    /// While it changes the store, commits, new transactions and checkpoints
    /// wait for it; `triples` is collected before, without blocking anything,
    /// and only once the database takes the insert: a refused call never
    /// pulls the iterator.
    ///
    /// # Errors
    ///
    /// Returns the read-only error on a read-only database, the
    /// database-closed error after `close()`, the incomplete-commit error after a commit
    /// that did not complete, and an error when a triple is no RDF triple.
    pub fn batch_insert_rdf(
        &self,
        triples: impl IntoIterator<Item = grafeo_core::graph::rdf::Triple>,
    ) -> Result<usize> {
        // The caller's iterator runs before the lock (one that calls the database cannot
        // deadlock against a close() waiting for it), and only once the call is allowed: a
        // closed, read-only or poisoned database pulls nothing.
        self.live()?.check_import_allowed()?;
        let triples: Vec<grafeo_core::graph::rdf::Triple> = triples.into_iter().collect();
        self.live()?.batch_insert_rdf(triples)
    }

    /// Loads the RDF file at `path` into the default graph as one bulk write,
    /// as [`batch_insert_rdf`](Self::batch_insert_rdf) inserts its triples:
    /// the file is parsed first, without blocking anything, and nothing is
    /// inserted when a line does not parse. `format` names the syntax, or
    /// `None` for the one the file's extension names (`.ttl`, `.nt`). Returns
    /// how many triples were new.
    ///
    /// The document's blank nodes are new nodes on every load, stored under
    /// labels of their own: `_:alix` in two loads names two nodes.
    ///
    /// [`load_rdf_into`](Self::load_rdf_into) loads into a named graph, and
    /// [`load_rdf_text`](Self::load_rdf_text) loads text.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.1: formats and options may be added. See
    /// <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// A file it cannot read or that is not UTF-8 text, a format it cannot
    /// tell from the extension, the line and reason of a parse error, and
    /// the errors of [`batch_insert_rdf`](Self::batch_insert_rdf).
    pub fn load_rdf(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<RdfFormat>,
    ) -> Result<usize> {
        self.live()?.load_rdf(path, format)
    }

    /// Loads the RDF file at `path` into `graph`, the named graph with that
    /// IRI (created when it does not exist), or the default graph for
    /// `None`, as [`load_rdf`](Self::load_rdf) loads it: one bulk write, in
    /// the WAL as one group, nothing inserted when a line does not parse.
    /// The triples are where `INSERT DATA { GRAPH <graph> { ... } }` puts
    /// them. Returns how many triples were new in that graph.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.1: formats and options may be added. See
    /// <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// The errors of [`load_rdf`](Self::load_rdf), and an empty graph name.
    pub fn load_rdf_into(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<RdfFormat>,
        graph: Option<&str>,
    ) -> Result<usize> {
        self.live()?.load_rdf_into(path, format, graph)
    }

    /// Loads `text`, RDF in `format`, into `graph` (the named graph with
    /// that IRI, created when it does not exist, or the default graph for
    /// `None`) as [`load_rdf_into`](Self::load_rdf_into) loads a file: one
    /// bulk write, nothing inserted when a line does not parse. Returns how
    /// many triples were new in that graph.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.1: formats and options may be added. See
    /// <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// The line and reason of a parse error, an empty graph name, and the
    /// errors of [`batch_insert_rdf`](Self::batch_insert_rdf).
    ///
    /// # Examples
    ///
    /// ```
    /// use grafeo_engine::{GrafeoDB, RdfFormat};
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let turtle = "@prefix ex: <http://example.org/> .\n\
    ///               ex:alix ex:knows ex:gus ; ex:city \"Amsterdam\" .";
    /// assert_eq!(db.load_rdf_text(turtle, RdfFormat::Turtle, None)?, 2);
    /// let people = Some("http://example.org/people");
    /// assert_eq!(db.load_rdf_text(turtle, RdfFormat::Turtle, people)?, 2);
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    pub fn load_rdf_text(
        &self,
        text: &str,
        format: RdfFormat,
        graph: Option<&str>,
    ) -> Result<usize> {
        self.live()?.load_rdf_text(text, format, graph)
    }

    /// Returns RDF schema information: the predicates with their triple
    /// counts, the named graphs, and the distinct subjects and objects of the
    /// default graph, all read at one committed epoch, so a commit running
    /// meanwhile is in all of it or none. After `close()` it returns an empty RDF schema; it
    /// returns a `Result` from 0.7.0.
    ///
    /// Only available when the RDF feature is enabled.
    #[must_use]
    pub fn rdf_schema(&self) -> crate::admin::SchemaInfo {
        self.live_if().map_or_else(
            || crate::admin::SchemaInfo::Rdf(crate::admin::RdfSchemaInfo::default()),
            |open| open.rdf_schema(),
        )
    }

    /// Validates the default graph against SHACL shapes in a named graph.
    ///
    /// # Errors
    ///
    /// Returns an error if shape parsing fails or the shapes graph doesn't exist.
    #[cfg(feature = "shacl")]
    pub fn validate_shacl(
        &self,
        shapes_graph: &str,
    ) -> grafeo_common::utils::error::Result<grafeo_core::graph::rdf::shacl::ValidationReport> {
        self.live()?.validate_shacl(shapes_graph)
    }
}
