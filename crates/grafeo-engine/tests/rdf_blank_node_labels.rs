//! Blank nodes are scoped as RDF and SPARQL scope them, also across processes: a document's
//! blank nodes are new ones on each load (Turtle and N-Triples), `INSERT DATA` makes new ones
//! for each request, `BNODE()` a new one on each call, and `BNODE(text)` one per text and
//! solution (SPARQL 1.1, 17.4.2.9). Labels used to count from zero in every process, so a load
//! or an insert in a later process took the label of a stored node and merged with it.
//!
//! What SPARQL computes, an export reads back, a blank node made from any text too. As SPARQL
//! 1.1 defines it, `STRLANG()` with a tag that no language tag has is an error.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main rdf_blank_node_labels::
//! ```

#![cfg(all(feature = "sparql", feature = "triple-store", feature = "grafeo-file"))]

use std::collections::BTreeSet;
use std::path::PathBuf;

use grafeo_common::types::Value;
use grafeo_common::types::rdf::Term;
use grafeo_engine::{GrafeoDB, RdfFormat};

const PATH_VAR: &str = "GRAFEO_BLANK_NODE_PATH";
const WRITE_VAR: &str = "GRAFEO_BLANK_NODE_WRITE";
const NAME_VAR: &str = "GRAFEO_BLANK_NODE_NAME";

/// The terms of every row of `query`.
fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<Value>> {
    db.execute_sparql(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .to_vec()
}

/// The blank nodes that have a name: one per person written.
fn named_nodes(db: &GrafeoDB) -> BTreeSet<String> {
    rows(db, "SELECT ?s WHERE { ?s <http://ex.org/name> ?n }")
        .into_iter()
        .map(|row| match &row[0] {
            Value::RdfTerm(term) if term.is_blank_node() => term.to_string(),
            other => panic!("a named node is a blank node, got {other:?}"),
        })
        .collect()
}

/// The child: writes the blank node of one person to the database, the way the parent asks.
#[test]
fn write_one_person_child() {
    let Some(path) = std::env::var_os(PATH_VAR) else {
        return;
    };
    let name = std::env::var(NAME_VAR).unwrap();
    let db = GrafeoDB::open(PathBuf::from(path)).unwrap();
    match std::env::var(WRITE_VAR).unwrap().as_str() {
        "turtle" => {
            let text = format!("[] <http://ex.org/name> \"{name}\" .");
            assert_eq!(db.load_rdf_text(&text, RdfFormat::Turtle, None).unwrap(), 1);
        }
        "ntriples" => {
            let text = format!("_:b0 <http://ex.org/name> \"{name}\" .\n");
            assert_eq!(
                db.load_rdf_text(&text, RdfFormat::NTriples, None).unwrap(),
                1
            );
        }
        "insert data" => {
            db.execute_sparql(&format!(
                "INSERT DATA {{ _:b0 <http://ex.org/name> \"{name}\" }}"
            ))
            .unwrap();
        }
        "bnode" => {
            db.execute_sparql(&format!(
                "INSERT {{ ?b <http://ex.org/name> \"{name}\" }} WHERE {{ BIND(BNODE() AS ?b) }}"
            ))
            .unwrap();
        }
        "bnode with text" => {
            db.execute_sparql(&format!(
                "INSERT {{ ?b <http://ex.org/name> \"{name}\" }} \
                 WHERE {{ BIND(BNODE(\"person\") AS ?b) }}"
            ))
            .unwrap();
        }
        "construct template" => {
            db.execute_sparql(&format!(
                "INSERT {{ _:b <http://ex.org/name> \"{name}\" }} WHERE {{}}"
            ))
            .unwrap();
        }
        other => panic!("no such write: {other}"),
    }
    db.close().unwrap();
}

/// Each way of making a blank node, run in two processes one after the other on one file,
/// gives two nodes: the second process does not take the label of the first one's node.
#[test]
fn blank_nodes_made_in_two_processes_are_two_nodes() {
    for write in [
        "turtle",
        "ntriples",
        "insert data",
        "bnode",
        "bnode with text",
        "construct template",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        for name in ["Richard", "Jared"] {
            let mut child = grafeo_common::child_test!("write_one_person_child");
            child
                .env(PATH_VAR, &path)
                .env(WRITE_VAR, write)
                .env(NAME_VAR, name);
            let status = grafeo_common::testing::child_process::run(&mut child).unwrap();
            assert!(status.success(), "{write}: the child for {name} failed");
        }
        let db = GrafeoDB::open(&path).unwrap();
        assert_eq!(named_nodes(&db).len(), 2, "{write}");
        assert_eq!(
            rows(&db, "SELECT ?n WHERE { ?s <http://ex.org/name> ?n }").len(),
            2,
            "{write}"
        );
        db.close().unwrap();
    }
}

/// A document's blank nodes are its own (RDF 1.1 Concepts, 3.4): loading an N-Triples or a
/// Turtle document twice in one process gives new nodes the second time, and a Turtle label
/// that looks like the one the parser gives `[]` is another node than `[]`.
#[test]
fn a_document_loaded_twice_gives_new_blank_nodes() {
    let db = GrafeoDB::new_in_memory();
    for name in ["Gilfoyle", "Dinesh"] {
        let text = format!("_:b0 <http://ex.org/name> \"{name}\" .\n");
        db.load_rdf_text(&text, RdfFormat::NTriples, None).unwrap();
    }
    assert_eq!(named_nodes(&db).len(), 2, "N-Triples");

    let db = GrafeoDB::new_in_memory();
    let text = "_:a <http://ex.org/name> \"Monica\" . _:a <http://ex.org/role> \"partner\" .";
    for _ in 0..2 {
        db.load_rdf_text(text, RdfFormat::Turtle, None).unwrap();
    }
    assert_eq!(named_nodes(&db).len(), 2, "Turtle");
    assert_eq!(
        rows(
            &db,
            "SELECT ?s WHERE { ?s <http://ex.org/name> ?n ; <http://ex.org/role> ?r }"
        )
        .len(),
        2,
        "a label links the triples of its own document"
    );

    let db = GrafeoDB::new_in_memory();
    let text = "_:_g1 <http://ex.org/name> \"Erlich\" . [] <http://ex.org/name> \"Big Head\" .";
    db.load_rdf_text(text, RdfFormat::Turtle, None).unwrap();
    assert_eq!(named_nodes(&db).len(), 2, "a label and []");
}

/// `BNODE(text)` gives one blank node per text and solution: the same within a row, another
/// in another row and in another query (17.4.2.9, W3C test bnode01).
#[test]
fn bnode_of_a_text_is_one_node_per_text_and_solution() {
    let db = GrafeoDB::new_in_memory();
    let query = "SELECT ?s (BNODE(?s) AS ?a) (BNODE(?s) AS ?b) (BNODE(\"x\") AS ?c) \
                 WHERE { VALUES ?s { \"foo\" \"bar\" \"foo\" } }";
    let first = rows(&db, query);
    assert_eq!(first.len(), 3);
    let mut seen = BTreeSet::new();
    for row in &first {
        let [_, a, b, c] = &row[..] else {
            panic!("{row:?}")
        };
        assert!(
            matches!(a, Value::RdfTerm(term) if term.is_blank_node()),
            "{a:?}"
        );
        assert_eq!(a, b, "one text in one solution is one node");
        assert_ne!(a, c, "another text is another node");
        assert!(
            seen.insert(format!("{a:?}")),
            "a node per solution: {first:?}"
        );
        assert!(
            seen.insert(format!("{c:?}")),
            "a node per solution: {first:?}"
        );
    }
    for row in rows(&db, query) {
        assert!(
            !seen.contains(&format!("{:?}", row[1])),
            "another query makes new nodes"
        );
    }

    // In a BIND too, and an INSERT stores one node per solution.
    db.execute_sparql(
        "INSERT { ?b <http://ex.org/name> ?n } \
         WHERE { VALUES ?n { \"Laurie\" \"Peter\" } BIND(BNODE(\"investor\") AS ?b) }",
    )
    .unwrap();
    assert_eq!(named_nodes(&db).len(), 2);
}

/// `BNODE()` of no text is a new node on every call, also within one solution.
#[test]
fn bnode_without_a_text_is_a_new_node_on_every_call() {
    let db = GrafeoDB::new_in_memory();
    let found = rows(&db, "SELECT (BNODE() AS ?a) (BNODE() AS ?b) WHERE {}");
    assert_eq!(found.len(), 1);
    assert_ne!(found[0][0], found[0][1]);
}

/// What SPARQL writes, an export reads back: a blank node made from any text, an IRI with a
/// character the export escapes, and nothing that `STRLANG()` makes of a text no language tag
/// has (an error, so the solution has no value there).
#[test]
fn what_sparql_writes_an_export_reads_back() {
    let db = GrafeoDB::new_in_memory();
    for text in [
        "a b",
        "a>b",
        "",
        "-",
        ".",
        "a.",
        "\u{e9}t\u{e9}",
        "a\nb",
        "_:x",
        "a\\b",
    ] {
        let quoted = text.replace('\\', "\\\\").replace('\n', "\\n");
        db.execute_sparql(&format!(
            "INSERT {{ ?b <http://ex.org/name> \"{quoted}\" }} WHERE {{ BIND(BNODE(\"{quoted}\") AS ?b) }}"
        ))
        .unwrap();
    }
    db.execute_sparql(
        "INSERT { <http://ex.org/richard> ?p \"x\" . <http://ex.org/richard> <http://ex.org/q> ?l } \
         WHERE { BIND(IRI(\"http://ex.org/a>b\") AS ?p) BIND(STRLANG(\"x\", \"a b\") AS ?l) }",
    )
    .unwrap();
    let store = db.rdf_store();
    let exported = store.to_nquads().unwrap();
    let copy = GrafeoDB::new_in_memory();
    let loaded = copy
        .load_rdf_text(&exported, RdfFormat::NTriples, None)
        .unwrap_or_else(|error| panic!("the export does not load: {error}\n{exported}"));
    assert_eq!(loaded, 11, "{exported}");
    assert_eq!(named_nodes(&copy).len(), 10);
}

/// `STRLANG()` with a tag that no language tag has is an error, so unbound.
#[test]
fn strlang_with_a_tag_that_no_language_tag_has_is_unbound() {
    let db = GrafeoDB::new_in_memory();
    for (tag, valid) in [
        ("en-GB", true),
        ("nl", true),
        ("a b", false),
        ("", false),
        ("e.n", false),
    ] {
        let found = rows(
            &db,
            &format!("SELECT (STRLANG(\"x\", \"{tag}\") AS ?l) WHERE {{}}"),
        );
        let expected = if valid {
            Value::RdfTerm(Term::lang_literal("x", tag).into())
        } else {
            Value::Null
        };
        assert_eq!(found, vec![vec![expected]], "STRLANG(\"x\", \"{tag}\")");
    }
}

/// The triples of `rows` with each blank node named by what it stands beside, so that two
/// graphs that differ in their labels alone are equal.
fn graph(rows: &[Vec<Value>]) -> Vec<[String; 3]> {
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
    let text = |value: &Value| match value {
        Value::RdfTerm(term) => term.to_string(),
        other => format!("{other:?}"),
    };
    let rows: Vec<[String; 3]> = rows
        .iter()
        .map(|row| [text(&row[0]), text(&row[1]), text(&row[2])])
        .collect();
    let blanks: BTreeSet<&String> = rows
        .iter()
        .flatten()
        .filter(|term| term.starts_with("_:"))
        .collect();
    let mut names: std::collections::HashMap<&String, String> = blanks
        .iter()
        .map(|blank| (*blank, "_:".to_string()))
        .collect();
    let named = |term: &String, names: &std::collections::HashMap<&String, String>| {
        names.get(term).unwrap_or(term).clone()
    };
    for _ in 0..=blanks.len() {
        let next = blanks.iter().map(|blank| {
            let mut beside: Vec<_> = rows
                .iter()
                .filter(|[s, _, o]| s == *blank || o == *blank)
                .map(|[s, p, o]| {
                    (
                        s == *blank,
                        o == *blank,
                        named(s, &names),
                        p,
                        named(o, &names),
                    )
                })
                .collect();
            beside.sort();
            let hash = BuildHasherDefault::<DefaultHasher>::new().hash_one(beside);
            (*blank, format!("_:{hash:x}"))
        });
        names = next.collect();
    }
    let mut triples: Vec<[String; 3]> = rows
        .iter()
        .map(|triple| triple.each_ref().map(|term| named(term, &names)))
        .collect();
    triples.sort();
    triples
}

/// Triples with brackets and lists in them, `depth` levels at most, from the numbers of `next`.
fn some_triples(next: &mut impl FnMut(usize) -> usize, depth: usize) -> String {
    fn term(next: &mut impl FnMut(usize) -> usize, depth: usize) -> String {
        match next(if depth == 0 { 4 } else { 8 }) {
            0 => format!("{}", next(3)),
            1 => ["_:x", "_:b0", "_:anon0", "_:coll0"][next(4)].to_string(),
            2 => ["[]", "[ ]", "()", "( )"][next(4)].to_string(),
            3 => [":alix", ":gus", ":mia"][next(3)].to_string(),
            4 | 5 => format!("[ {} ]", properties(next, depth - 1)),
            _ => {
                let items: Vec<_> = (0..=next(3)).map(|_| term(next, depth - 1)).collect();
                format!("({})", items.join(" "))
            }
        }
    }
    fn properties(next: &mut impl FnMut(usize) -> usize, depth: usize) -> String {
        let mut lists = Vec::new();
        for _ in 0..=next(2) {
            let objects: Vec<_> = (0..=next(2)).map(|_| term(next, depth)).collect();
            let predicate = [":knows", ":likes", "a"][next(3)];
            lists.push(format!("{predicate} {}", objects.join(" , ")));
        }
        let end = ["", " ; "][next(2)];
        lists.join(" ; ") + end
    }
    let mut triples = Vec::new();
    for _ in 0..=next(3) {
        let subject = match next(4) {
            0 => format!("[ {} ]", properties(next, depth)),
            1 => format!("( {} )", term(next, depth)),
            2 => "_:x".to_string(),
            _ => ":alix".to_string(),
        };
        triples.push(format!("{subject} {}", properties(next, depth)));
    }
    triples.join(" . ")
}

/// Each `[` and each item of a list is a node of its own, in every form that holds triples
/// (SPARQL 1.1, 4.1.4: "A unique blank node will be used to form the triple pattern"). Turtle
/// reads the same text, and gives the graph each form is compared with.
#[test]
fn a_bracket_is_a_node_of_its_own_in_every_form() {
    let mut texts: Vec<String> = [
        ":alix :knows [ :name 1 ] . :gus :knows [ :name 2 ]",
        ":alix :knows [ :knows [ :name 1 ] ]",
        ":alix :knows [ :name 1 ] , [ :name 2 ]",
        ":alix :name 3 ; :knows [ :name 1 ] ; :knows [ :name 2 ]",
        ":alix :knows _:x . _:x :name 1 . :gus :knows _:x",
        ":alix :likes ( 1 2 ) . :gus :likes ( 3 )",
        ":alix :likes ( [ :name 1 ] ( 2 [ :name 3 ] ) () [] )",
        "[ :name 1 ] :knows [] , [ ]",
        "[ :name 1 ; :knows [ :name 2 ] ] . [] :name 3",
        "( 1 [ :name 2 ] ) :likes _:anon0 . [] :likes _:b0 , _:coll0 , _:_anon0 , _:_coll0",
        "[ :name 1 ; ] :knows 2 ;",
    ]
    .map(str::to_string)
    .into();
    let mut state = 1_u32;
    let mut next = |below: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) as usize % below
    };
    texts.extend((0..200).map(|_| some_triples(&mut next, 3)));

    const ALL: &str = "SELECT ?s ?p ?o WHERE { ?s ?p ?o }";
    let prefix = "PREFIX : <http://ex.org/> ";
    let mut wrong = Vec::new();
    for text in &texts {
        let db = GrafeoDB::new_in_memory();
        db.load_rdf_text(&format!("{prefix}{text} ."), RdfFormat::Turtle, None)
            .unwrap_or_else(|error| panic!("{text}: {error}"));
        let want = graph(&rows(&db, ALL));
        let mut check = |form: &str, found: Vec<Vec<Value>>| {
            if graph(&found) != want {
                wrong.push(format!("{form}: {text}"));
            }
        };
        for form in ["INSERT DATA { # }", "INSERT { # } WHERE {}"] {
            let db = GrafeoDB::new_in_memory();
            rows(&db, &format!("{prefix}{}", form.replace('#', text)));
            check(form, rows(&db, ALL));
        }
        let construct = format!("{prefix}CONSTRUCT {{ {text} }} WHERE {{}}");
        check("CONSTRUCT", rows(&db, &construct));

        // Another graph's brackets are nodes of their own too.
        let db2 = GrafeoDB::new_in_memory();
        rows(
            &db2,
            &format!("{prefix}INSERT DATA {{ {text} . GRAPH :g {{ :mia :knows [ :name 7 ] }} }}"),
        );
        check("beside a GRAPH", rows(&db2, ALL));
        let shared = format!(
            "{prefix}SELECT ?x WHERE {{ GRAPH :g {{ :mia :knows ?x }} {{ ?x ?p ?o }} UNION {{ ?s ?p ?x }} }}"
        );
        if !rows(&db2, &shared).is_empty() {
            wrong.push(format!("shared with a GRAPH: {text}"));
        }

        // As a pattern, a text finds the graph it wrote.
        if want.len() < 40 {
            let found = rows(&db, &format!("{prefix}ASK {{ {text} }}"));
            if found != [[Value::Bool(true)]] {
                wrong.push(format!("ASK: {text}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A DELETE with a blank node it does not take (SPARQL 1.1 grammar, note 9) is a syntax error
/// that changes nothing, and an open transaction goes on after it.
#[test]
fn a_delete_refused_for_a_blank_node_changes_nothing() {
    const ALL: &str = "SELECT ?s ?p ?o WHERE { ?s ?p ?o } ORDER BY ?s ?p ?o";
    for delete in [
        "DELETE { ?s :knows [ :name ?n ] } WHERE { ?s :knows ?x . ?x :name ?n }",
        "DELETE { ?s :age ?a . ?s :knows [] } WHERE { ?s :age ?a }",
        "WITH :work DELETE { ?s :likes ( 1 ) } WHERE { ?s :likes ?l }",
        "DELETE WHERE { ?s :age ?a ; :knows [] }",
        "DELETE WHERE { [] :name ?n }",
        "DELETE WHERE { GRAPH :work { ?s :likes [] } }",
        "DELETE DATA { :alix :age 31 . _:x :name \"Gus\" }",
        "DELETE DATA { :alix :age 31 . GRAPH :work { :alix :likes [] } }",
    ] {
        let db = GrafeoDB::new_in_memory();
        let mut session = db.session();
        session
            .execute_sparql(
                "PREFIX : <http://ex.org/> INSERT DATA { :alix :age 31 ; :knows :gus . \
                 :gus :name \"Gus\" . GRAPH :work { :alix :likes ( 1 ) } }",
            )
            .unwrap();
        session.begin_transaction().unwrap();
        session
            .execute_sparql("PREFIX : <http://ex.org/> INSERT DATA { :mia :name \"Mia\" }")
            .unwrap();
        let all = |found: grafeo_engine::database::QueryResult| found.rows().to_vec();
        let before = all(session.execute_sparql(ALL).unwrap());
        assert_eq!(before.len(), 4);

        let error = session
            .execute_sparql(&format!("PREFIX : <http://ex.org/> {delete}"))
            .expect_err(delete)
            .to_string();
        assert!(
            error.contains("use a variable, such as ?x"),
            "{delete}: {error}"
        );
        assert_eq!(
            all(session.execute_sparql(ALL).unwrap()),
            before,
            "{delete}"
        );

        session.commit().unwrap();
        assert_eq!(rows(&db, ALL), before, "{delete}");
        let work = "SELECT ?s WHERE { GRAPH <http://ex.org/work> { ?s ?p ?o } }";
        assert_eq!(rows(&db, work).len(), 3, "{delete}");
    }
}
