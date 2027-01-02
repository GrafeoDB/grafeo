//! SHACL target resolution.
//!
//! Resolves the set of focus nodes for a shape by evaluating its target
//! declarations against the data graph.

use std::collections::HashSet;

use crate::graph::rdf::{GraphAt, Term, TriplePattern};

use super::shape::{RDF, SUB_CLASS_OF, Shape, Target};

/// Resolves all focus nodes for a shape by evaluating its target declarations.
///
/// Multiple targets on a single shape produce the deduplicated union of all
/// matching nodes.
pub fn resolve_targets(shape: &Shape, data_graph: GraphAt<'_>) -> Vec<Term> {
    let mut focus_nodes: HashSet<Term> = HashSet::new();

    for target in shape.targets() {
        match target {
            Target::Class(class) => {
                resolve_class_target(class, data_graph, &mut focus_nodes);
            }
            Target::Node(node) => {
                focus_nodes.insert(node.clone());
            }
            Target::SubjectsOf(predicate) => {
                for triple in data_graph.triples_with_predicate(predicate) {
                    focus_nodes.insert(triple.subject().clone());
                }
            }
            Target::ObjectsOf(predicate) => {
                for triple in data_graph.triples_with_predicate(predicate) {
                    focus_nodes.insert(triple.object().clone());
                }
            }
        }
    }

    // Implicit class target: if the shape IRI itself is used as the object
    // of an rdf:type triple in the data graph, those subjects are targets.
    if shape.targets().is_empty() && shape.id().is_iri() {
        resolve_class_target(shape.id(), data_graph, &mut focus_nodes);
    }

    focus_nodes.into_iter().collect()
}

/// Finds all instances of the given class: the subjects with the class, or a
/// subclass of it at any depth in the data graph, as an `rdf:type`.
fn resolve_class_target(class: &Term, data_graph: GraphAt<'_>, out: &mut HashSet<Term>) {
    let subjects = |predicate: &str, class: &Term| {
        data_graph.find(&TriplePattern {
            subject: None,
            predicate: Some(Term::iri(predicate)),
            object: Some(class.clone()),
        })
    };
    let mut seen = HashSet::from([class.clone()]);
    let mut classes = vec![class.clone()];
    while let Some(class) = classes.pop() {
        for triple in subjects(RDF::TYPE, &class) {
            out.insert(triple.subject().clone());
        }
        for triple in subjects(SUB_CLASS_OF, &class) {
            if seen.insert(triple.subject().clone()) {
                classes.push(triple.subject().clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::shape::{NodeShape, Severity};
    use super::*;
    use crate::graph::rdf::{RdfStore, Triple};

    /// The view the tests read through.
    static LATEST: crate::graph::rdf::RdfView =
        crate::graph::rdf::RdfView::latest(crate::graph::rdf::LatestUse::Test);

    fn make_node_shape(id: &str, targets: Vec<Target>) -> Shape {
        Shape::Node(NodeShape {
            id: Term::iri(id),
            targets,
            property_shapes: Vec::new(),
            constraints: Vec::new(),
            deactivated: false,
            severity: Severity::Violation,
            messages: Vec::new(),
        })
    }

    fn sample_data() -> RdfStore {
        let store = RdfStore::new();
        let rdf_type = Term::iri(RDF::TYPE);
        let person = Term::iri("http://ex.org/Person");
        let city = Term::iri("http://ex.org/City");
        let likes = Term::iri("http://ex.org/likes");

        store.insert(Triple::new(
            Term::iri("http://ex.org/alix"),
            rdf_type.clone(),
            person.clone(),
        ));
        store.insert(Triple::new(
            Term::iri("http://ex.org/gus"),
            rdf_type.clone(),
            person.clone(),
        ));
        store.insert(Triple::new(
            Term::iri("http://ex.org/amsterdam"),
            rdf_type,
            city,
        ));
        store.insert(Triple::new(
            Term::iri("http://ex.org/alix"),
            likes.clone(),
            Term::iri("http://ex.org/amsterdam"),
        ));
        store.insert(Triple::new(
            Term::iri("http://ex.org/gus"),
            likes,
            Term::iri("http://ex.org/berlin"),
        ));

        store
    }

    #[test]
    fn target_class_resolves_instances() {
        let data = sample_data();
        let shape = make_node_shape(
            "http://ex.org/S",
            vec![Target::Class(Term::iri("http://ex.org/Person"))],
        );
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert_eq!(nodes.len(), 2);
    }

    /// The nodes `sh:targetClass ex:c0` gives, by their local name, for
    /// `(subject, superclass)` and `(instance, class)` pairs.
    fn instances_of_c0(classes: &[(&str, &str)], instances: &[(&str, &str)]) -> Vec<String> {
        let ex = |name: &str| Term::iri(format!("http://ex.org/{name}"));
        let data = RdfStore::new();
        for (sub, class) in classes {
            data.insert(Triple::new(ex(sub), Term::iri(SUB_CLASS_OF), ex(class)));
        }
        for (node, class) in instances {
            data.insert(Triple::new(ex(node), Term::iri(RDF::TYPE), ex(class)));
        }
        let shape = make_node_shape("http://ex.org/S", vec![Target::Class(ex("c0"))]);
        let mut nodes: Vec<String> = resolve_targets(&shape, data.at(&LATEST))
            .iter()
            .map(|node| node.to_string().replace("http://ex.org/", ""))
            .collect();
        nodes.sort();
        nodes
    }

    #[test]
    fn target_class_takes_the_instances_of_subclasses() {
        let chain = [("c1", "c0"), ("c2", "c1"), ("c3", "c2"), ("c0", "top")];
        let typed = [("alix", "c0"), ("gus", "c1"), ("vincent", "c3")];
        assert_eq!(
            instances_of_c0(&chain, &typed),
            ["<alix>", "<gus>", "<vincent>"]
        );
        assert!(
            instances_of_c0(&chain, &[("jules", "top")]).is_empty(),
            "an instance of a superclass is not an instance of the class"
        );
    }

    #[test]
    fn target_class_reads_each_class_once() {
        let cycle = [("c0", "c0"), ("c1", "c0"), ("c2", "c1"), ("c0", "c2")];
        assert_eq!(instances_of_c0(&cycle, &[("gus", "c2")]), ["<gus>"]);
        let two_ways = [("c1", "c0"), ("c2", "c0"), ("c3", "c1"), ("c3", "c2")];
        let typed = [("gus", "c1"), ("gus", "c2"), ("gus", "c3")];
        assert_eq!(instances_of_c0(&two_ways, &typed), ["<gus>"]);
    }

    #[test]
    fn target_node_returns_specified_node() {
        let data = sample_data();
        let shape = make_node_shape(
            "http://ex.org/S",
            vec![Target::Node(Term::iri("http://ex.org/alix"))],
        );
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert_eq!(nodes.len(), 1);
        assert!(nodes.contains(&Term::iri("http://ex.org/alix")));
    }

    #[test]
    fn target_subjects_of() {
        let data = sample_data();
        let shape = make_node_shape(
            "http://ex.org/S",
            vec![Target::SubjectsOf(Term::iri("http://ex.org/likes"))],
        );
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert_eq!(nodes.len(), 2); // alix and gus
    }

    #[test]
    fn target_objects_of() {
        let data = sample_data();
        let shape = make_node_shape(
            "http://ex.org/S",
            vec![Target::ObjectsOf(Term::iri("http://ex.org/likes"))],
        );
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert_eq!(nodes.len(), 2); // amsterdam and berlin
    }

    #[test]
    fn implicit_class_target() {
        let data = sample_data();
        // Shape IRI matches a class used in rdf:type, no explicit targets
        let shape = make_node_shape("http://ex.org/Person", vec![]);
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert_eq!(nodes.len(), 2); // alix and gus
    }

    #[test]
    fn multiple_targets_produce_union() {
        let data = sample_data();
        let shape = make_node_shape(
            "http://ex.org/S",
            vec![
                Target::Class(Term::iri("http://ex.org/Person")),
                Target::Node(Term::iri("http://ex.org/amsterdam")),
            ],
        );
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert_eq!(nodes.len(), 3); // alix, gus, amsterdam
    }

    #[test]
    fn empty_target_set() {
        let data = sample_data();
        let shape = make_node_shape(
            "http://ex.org/S",
            vec![Target::Class(Term::iri("http://ex.org/NonExistent"))],
        );
        let nodes = resolve_targets(&shape, data.at(&LATEST));
        assert!(nodes.is_empty(), "{nodes:?}");
    }

    #[test]
    fn target_with_named_graph() {
        let store = RdfStore::new();
        let graph = store.graph_or_create("http://ex.org/g1");
        let rdf_type = Term::iri(RDF::TYPE);
        let person = Term::iri("http://ex.org/Person");
        graph.insert(Triple::new(
            Term::iri("http://ex.org/alix"),
            rdf_type,
            person,
        ));

        let shape = make_node_shape(
            "http://ex.org/S",
            vec![Target::Class(Term::iri("http://ex.org/Person"))],
        );
        let nodes = resolve_targets(&shape, graph.at(&LATEST));
        assert_eq!(nodes.len(), 1);
    }
}
