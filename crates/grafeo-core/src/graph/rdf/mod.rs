//! RDF (Resource Description Framework) Graph Model.
//!
//! This module implements an RDF triple store following the W3C RDF 1.1 specification.
//!
//! RDF represents data as triples (Subject, Predicate, Object) forming a directed graph
//! where edges are predicates connecting subject and object nodes.
//!
//! # Key Concepts
//!
//! - **IRI**: Internationalized Resource Identifier, uniquely identifies resources
//! - **Blank Node**: Anonymous node within a graph
//! - **Literal**: Data value (string, number, date, etc.) with optional datatype/language
//! - **Triple**: The fundamental unit (subject, predicate, object)
//! - **Named Graph**: A set of triples identified by an IRI
//!
//! # Example
//!
//! ```
//! use grafeo_core::graph::rdf::{LatestUse, RdfStore, RdfView, Term, Triple};
//!
//! let store = RdfStore::new();
//!
//! // Add a triple: <http://example.org/alix> <http://xmlns.com/foaf/0.1/name> "Alix"
//! store.insert(Triple::new(
//!     Term::iri("http://example.org/alix"),
//!     Term::iri("http://xmlns.com/foaf/0.1/name"),
//!     Term::literal("Alix"),
//! ));
//!
//! // Query triples with a specific subject, in the newest committed state
//! // (a database's reader reads at its snapshot instead)
//! let subject = Term::iri("http://example.org/alix");
//! let view = RdfView::latest(LatestUse::Test);
//! for triple in store.triples_with_subject(&view, &subject) {
//!     println!("{:?}", triple);
//! }
//! ```

pub(crate) mod chunked;
mod dictionary;
mod graph_store_adapter;
pub mod nquads;
pub mod overlay;
pub(crate) mod path_budget;
pub mod section;
pub mod sink;
mod store;
/// The RDF term types live in grafeo-common, so `Value` can hold them; this
/// module keeps the `term` paths the rest of the RDF model uses.
mod term {
    pub use grafeo_common::types::rdf::{
        BlankNode, Iri, Literal, Term, TermParseError, resolve_iri, unescape_iri,
    };

    #[cfg(test)]
    pub(crate) use grafeo_common::types::rdf::testing::unusual_terms;
}
mod triple;
pub mod turtle;

#[cfg(feature = "shacl")]
pub mod shacl;

pub use dictionary::{DictionaryEntry, DictionaryFull, TermDictionary};
pub use graph_store_adapter::RdfGraphStoreAdapter;
pub use overlay::{LatestUse, RdfOverlay, RdfView, SnapshotGone};
pub use section::RdfStoreSection;
pub use sink::{BatchInsertSink, CountSink, TripleSink, VecSink};
pub use store::{
    Applied, ApplyMode, BulkLoadResult, CommitChange, GraphAt, NTriplesError, RdfStore,
    RdfStoreConfig, STATISTICS_MIN_DRIFT, parse_ntriples, parse_ntriples_text,
};
pub use term::{BlankNode, Iri, Literal, Term, TermParseError};
pub use triple::{Triple, TriplePattern};
