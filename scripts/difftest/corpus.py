"""The difftest corpus: fixtures and the queries that run on them.

The fixtures are built so that mistakes show. Nodes carry a property `w` of 100 and
up, edges one below 100, so an edge read as a node (or the reverse) gives a value from
the wrong range. `chain` has 5,000 nodes, so sorts, cuts and skips cross row batches.

Each case has an id, the query, the languages it runs in, its fixture, and whether its
rows are ordered (unordered rows compare as a multiset). Queries only read: each fixture
is built once and shared by its cases. The one exception is the `writes` fixture, an empty
database of its own on which the writes of section BR run in order, with reads of what
they wrote. Results are matched by id and
language, so never change or reuse an id: add new cases at the end of a section, or
start a new section.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

GQL = ("gql",)
CYPHER = ("cypher",)
BOTH = ("gql", "cypher")
# SQL/PGQ, for its own cases (`parity` compares GQL and Cypher only)
SQL = ("sql",)
# SPARQL, on the RDF fixtures
SPARQL = ("sparql",)
# Gremlin, for its own cases
GREMLIN = ("gremlin",)
LANGUAGES = frozenset(BOTH + SQL + SPARQL + GREMLIN)


@dataclass(frozen=True)
class Case:
    id: str
    query: str
    languages: tuple[str, ...] = BOTH
    fixture: str = "social"
    ordered: bool = False
    # Parameters as (name, value) pairs; empty runs the query without any.
    params: tuple[tuple[str, object], ...] = ()


def social(grafeo):
    """Five people and three cities. KNOWS: a triangle Alix, Gus, Vincent, plus
    Alix to Jules and Jules to Mia. LIVES_IN: Alix in Amsterdam, Gus in Berlin, Mia in
    Paris. Jules, Mia and Berlin have no `w`."""
    db = grafeo.GrafeoDB()
    people = [
        ("Alix", 30, 100),
        ("Gus", 25, 101),
        ("Vincent", 40, 103),
        ("Jules", 35, None),
        ("Mia", 28, None),
    ]
    for name, age, w in people:
        props = f"name: '{name}', age: {age}" + (f", w: {w}" if w is not None else "")
        db.execute(f"INSERT (:Person {{{props}}})")
    for name, w in [("Amsterdam", 104), ("Berlin", None), ("Paris", 105)]:
        props = f"name: '{name}'" + (f", w: {w}" if w is not None else "")
        db.execute(f"INSERT (:City {{{props}}})")
    knows = [
        ("Alix", "Gus", 2010, 1),
        ("Gus", "Vincent", 2012, 2),
        ("Vincent", "Alix", 2015, 3),
        ("Jules", "Mia", 2020, 4),
        ("Alix", "Jules", 2018, 5),
    ]
    for a, b, since, w in knows:
        db.execute(
            f"MATCH (a:Person {{name: '{a}'}}), (b:Person {{name: '{b}'}}) "
            f"INSERT (a)-[:KNOWS {{since: {since}, w: {w}}}]->(b)"
        )
    lives = [
        ("Alix", "Amsterdam", 5, 6),
        ("Gus", "Berlin", 3, 7),
        ("Mia", "Paris", 1, 8),
    ]
    for a, c, years, w in lives:
        db.execute(
            f"MATCH (a:Person {{name: '{a}'}}), (c:City {{name: '{c}'}}) "
            f"INSERT (a)-[:LIVES_IN {{years: {years}, w: {w}}}]->(c)"
        )
    return db


def chain(grafeo):
    """5,000 `N` nodes (`i` 0 to 4999, `m` = i % 7) linked by NEXT edges (`k` = i)."""
    db = grafeo.GrafeoDB()
    db.execute("UNWIND range(0, 4999) AS i INSERT (:N {i: i, m: i % 7})")
    db.execute(
        "MATCH (a:N), (b:N) WHERE b.i = a.i + 1 INSERT (a)-[:NEXT {k: a.i}]->(b)"
    )
    return db


def empty(grafeo):
    return grafeo.GrafeoDB()


def writes(grafeo):
    """An empty database for the cases that write (sections BR, BS, BU, ES, EU, EV, FA, FU, GA, GD, GE and GF),
    which no other case reads."""
    return grafeo.GrafeoDB()


def labels(grafeo, indexed=False):
    """Skewed labels: 1,988 `Graph` nodes (`g0` to `g1987`), three nodes with `Graph`
    and `Repository` (`r0` to `r2`) and 19 `Repository` nodes (`p0` to `p18`), each with
    `id` and `n` (its number); every `r<i>` HAS `g<i>`. `Tag` and `Topic` have three nodes
    each, `t0` has both. With `indexed`, a property index on `id`."""
    db = grafeo.GrafeoDB()
    if indexed:
        db.create_property_index("id")
    for label, prefix, count in [
        ("Graph", "g", 1988),
        ("Graph:Repository", "r", 3),
        ("Repository", "p", 19),
    ]:
        db.execute(
            f"UNWIND range(0, {count - 1}) AS i "
            f"INSERT (:{label} {{id: '{prefix}' + toString(i), n: i, w: 100 + i}})"
        )
    db.execute(
        "MATCH (r:Repository), (g:Graph) WHERE r.id STARTS WITH 'r' "
        "AND g.id = 'g' + toString(r.n) INSERT (r)-[:HAS {w: r.n}]->(g)"
    )
    db.execute("INSERT (:Tag:Topic {id: 't0'}), (:Tag {id: 't1'}), (:Tag {id: 't2'})")
    db.execute("INSERT (:Topic {id: 'u1'}), (:Topic {id: 'u2'})")
    return db


def labels_indexed(grafeo):
    """`labels` with a property index on `id`."""
    return labels(grafeo, indexed=True)


def labels_compacted(grafeo):
    """`labels` after `compact()`: a columnar table per label set, so `r0` to `r2` and
    `t0` are rows of the tables of their two labels."""
    db = labels(grafeo)
    db.compact()
    return db


def search(grafeo):
    """Files `a.rs` and `b.rs`, and four `Doc` nodes with a 2-dimensional `emb` and a
    `body`: Amsterdam ([1, 0], 'graph database'), Berlin ([0, 1], 'rust compiler'), Paris
    ([0.8, 0.6], 'graph theory') and Prague ([0.3, 0.95], 'query planner'). A cosine vector
    index on `Doc.emb` and a text index on `Doc.body`."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:File {name: 'a.rs'}), (:File {name: 'b.rs'})")
    for name, emb, body in [
        ("Amsterdam", "[1.0, 0.0]", "graph database"),
        ("Berlin", "[0.0, 1.0]", "rust compiler"),
        ("Paris", "[0.8, 0.6]", "graph theory"),
        ("Prague", "[0.3, 0.95]", "query planner"),
    ]:
        db.execute(
            f"INSERT (:Doc {{name: '{name}', emb: vector({emb}), body: '{body}'}})"
        )
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'cosine'")
    db.execute("CREATE INDEX doc_body FOR (n:Doc) ON (n.body) USING TEXT")
    return db


def list_embeddings(grafeo):
    """A 3-dimensional cosine vector index on `Doc.emb`, `Doc` Amsterdam with the vector
    [0, 0, 1] and `Doc` Lisbon without an `emb` (#587)."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (:Doc {name: 'Amsterdam', emb: vector([0.0, 0.0, 1.0])}), (:Doc {name: 'Lisbon'})"
    )
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 3 METRIC 'cosine'")
    return db


def typed(grafeo):
    """Type DDL and the writes after it: `City` with a node type default (`country`
    'NL'), `ROUTE` between cities with an edge type default (`km` 88), Paris to Prague
    without `km`, Berlin to Amsterdam with `km` 3; and a graph type in ISO's brace form
    that declares `Stop` and `LEG`. Every statement runs on 0.5.44 too."""
    db = grafeo.GrafeoDB()
    db.execute("CREATE NODE TYPE City (name STRING, country STRING DEFAULT 'NL')")
    db.execute(
        "CREATE EDGE TYPE ROUTE CONNECTING (City) TO (City) (km INT64 DEFAULT 88)"
    )
    db.execute("INSERT (:City {name: 'Paris'})-[:ROUTE]->(:City {name: 'Prague'})")
    db.execute(
        "INSERT (:City {name: 'Berlin'})-[:ROUTE {km: 3}]->(:City {name: 'Amsterdam'})"
    )
    db.execute(
        "CREATE GRAPH TYPE stops "
        "{ (:Stop {name STRING NOT NULL, zone INT64})-[:LEG {minutes INT64}]->(:Stop) }"
    )
    return db


def mixed(grafeo, indexed=False):
    """`Doc` nodes whose `p` is 42 as an integer, a float and three strings ('42', '042',
    '42.0'), two numbers within EPSILON of each other (0.1 + 0.2 and 0.3) and a word,
    each named `n` after its kind, and one `Other` node. With `indexed`, a property index
    on `p`."""
    db = grafeo.GrafeoDB()
    if indexed:
        db.create_property_index("p")
    for name, value in [
        ("int", "42"),
        ("float", "42.0"),
        ("string", "'42'"),
        ("padded", "'042'"),
        ("decimal", "'42.0'"),
        ("sum", "0.1 + 0.2"),
        ("tenths", "0.3"),
        ("word", "'abc'"),
    ]:
        db.execute(f"INSERT (:Doc {{n: '{name}', p: {value}}})")
    db.execute("INSERT (:Other {n: 'other'})")
    return db


def procedures(grafeo):
    """Two stored procedures for section BZ: `pair(a, ab, abc)` returns its three
    arguments, `same(x)` returns its one; Alix and Gus as `Person` nodes. For section HJ:
    `gus()` returns the node Gus, `gus_list()` a list of it."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:Person {name: 'Alix'}), (:Person {name: 'Gus'})")
    db.execute(
        "CREATE PROCEDURE pair(a STRING, ab STRING, abc STRING) "
        "RETURNS (a STRING, ab STRING, abc STRING) AS { RETURN $abc AS abc, $a AS a, $ab AS ab }"
    )
    db.execute("CREATE PROCEDURE same(x ANY) RETURNS (v ANY) AS { RETURN $x AS v }")
    db.execute(
        "CREATE PROCEDURE gus() RETURNS (q NODE) AS { MATCH (q:Person {name: 'Gus'}) RETURN q }"
    )
    db.execute(
        "CREATE PROCEDURE gus_list() RETURNS (q LIST) AS { MATCH (p:Person {name: 'Gus'}) RETURN collect(p) AS q }"
    )
    return db


def loops(grafeo):
    """Mia KNOWS herself (since 1) and Gus (since 2), Gus KNOWS Alix (since 3), for
    section CB."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (m:Person {name: 'Mia'})-[:KNOWS {since: 1}]->(m), "
        "(m)-[:KNOWS {since: 2}]->(g:Person {name: 'Gus'}), "
        "(g)-[:KNOWS {since: 3}]->(:Person {name: 'Alix'})"
    )
    return db


def merges(grafeo):
    """Alix, Gus and Vincent, and Alix KNOWS Gus, for section CC, whose cases write in
    order."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (a:Person {name: 'Alix'}), (g:Person {name: 'Gus'}), "
        "(:Person {name: 'Vincent'}), (a)-[:KNOWS]->(g)"
    )
    return db


def weighted(grafeo):
    """A chain 0 -> 1 -> 2 -> 3 of KNOWS edges weighing 20, 30 and 5, for sections CD and CE."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (:P {i: 0})-[:KNOWS {w: 20}]->(:P {i: 1})-[:KNOWS {w: 30}]->(:P {i: 2})"
        "-[:KNOWS {w: 5}]->(:P {i: 3})"
    )
    return db


def decimal_weights(grafeo):
    """Three nodes s (0), m (1) and t (2) with edges whose weights, capacities and costs are
    decimals: s -> m (w 0.25, cap 2.5, cost 0.5), m -> t (w 0.5, cap 4.5, cost 0.25) and
    s -> t (w 1.0, cap 2.0, cost 3.0). For section DE."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (s:N)-[:R {w: 0.25, cap: 2.5, cost: 0.5}]->(m:N), "
        "(m)-[:R {w: 0.5, cap: 4.5, cost: 0.25}]->(t:N), (s)-[:R {w: 1.0, cap: 2.0, cost: 3.0}]->(t)"
    )
    return db


def leads(grafeo):
    """Node type `Customer (spend FLOAT64)` and two leads with an integer `spend`, for
    section CF, whose cases add the label in order."""
    db = grafeo.GrafeoDB()
    db.execute("CREATE NODE TYPE Customer (spend FLOAT64)")
    db.execute("INSERT (:Lead {id: 1, spend: 3}), (:Lead {id: 2, spend: 19})")
    return db


def quoted(grafeo):
    """Alix alone, for section CK, whose cases set and remove names in backticks in
    order."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:Person {name: 'Alix'})")
    return db


def graphs(grafeo):
    """Gus in the default graph; Alix, who KNOWS Paris, in the graph floria. The session
    is back on the default graph."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:Person {name: 'Gus', w: 101})")
    db.execute("CREATE GRAPH floria")
    db.execute("USE GRAPH floria")
    db.execute(
        "INSERT (:Person {name: 'Alix', w: 100})-[:KNOWS {since: 2010, w: 1}]->(:City {name: 'Paris', w: 105})"
    )
    db.execute("USE GRAPH default")
    return db


def mixed_indexed(grafeo):
    """`mixed` with a property index on `p`."""
    return mixed(grafeo, indexed=True)


# Fixtures of their own, whose cases run in corpus order and read what the writes
# before them left: the only fixtures a case may write to, each with the sections
# whose cases use it. Every other fixture is built once and shared, so a write would
# change what later cases see.
# The prefixes of the SPARQL cases.
RDF_PREFIXES = (
    "PREFIX ex: <http://ex.org/> PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> "
)


def rdf(grafeo):
    """Three people with literals of several kinds: plain, tagged (in two cases of one
    tag), typed (a non-canonical integer and decimal, a double, booleans, a date, an
    integer that is not one, a custom datatype), an IRI and a blank node as objects."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        RDF_PREFIXES
        + """INSERT DATA {
        ex:alix ex:name "Alix" ; ex:age 30 ; ex:score "1.50"^^xsd:decimal ;
            ex:height 1.7e0 ; ex:active true ; ex:nick "Lix"@en, "Lix"@FR ;
            ex:city ex:amsterdam ; ex:joined "2020-01-15"^^xsd:date .
        ex:gus ex:name "Gus" ; ex:age "025"^^xsd:integer ; ex:score 2 ;
            ex:active "false"^^xsd:boolean ; ex:city ex:berlin ; ex:code "019" .
        ex:vincent ex:name "Vincent" ; ex:age 40 ; ex:score "abc"^^xsd:integer ;
            ex:custom "x"^^ex:type ; ex:knows _:b1 .
        _:b1 ex:name "Blank" .
        ex:amsterdam ex:label "Amsterdam"@nl .
        ex:berlin ex:label "Berlin" .
        }"""
    )
    return db


def rdf_writes(grafeo):
    """An empty RDF database, for the SPARQL writes of section DD."""
    return grafeo.GrafeoDB()


def label_mix(grafeo):
    """Five nodes, one per kind of label set, with an edge to a hub and from it."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (a:A {name: 'Alix', k: 1}), (g:B {name: 'Gus', k: 1}), (v:A:B {name: 'Vincent', k: 1}), (j:C {name: 'Jules', k: 1}), (m {name: 'Mia', k: 1}), (t:T {name: 'Amsterdam', tk: 1}), (a)-[:R]->(t), (g)-[:R]->(t), (v)-[:R]->(t), (j)-[:R]->(t), (m)-[:R]->(t), (t)-[:S]->(a), (t)-[:S]->(g), (t)-[:S]->(v), (t)-[:S]->(j), (t)-[:S]->(m)"
    )
    return db


def label_writes(grafeo):
    """An empty database for section DX, whose cases write in corpus order."""
    return grafeo.GrafeoDB()


def merge_nulls(grafeo):
    """An empty database for section EN, whose cases write in corpus order."""
    return grafeo.GrafeoDB()


def rdf_graphs(grafeo):
    """A default graph and two named ones, for the dataset clauses of sections DY and DZ."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "INSERT DATA { <urn:d> <urn:p> 0 . GRAPH <urn:g1> { <urn:a> <urn:p> 1 . <urn:a> <urn:q> <urn:b> . <urn:b> <urn:q> <urn:c> } GRAPH <urn:g2> { <urn:a> <urn:p> 2 . <urn:x> <urn:q> <urn:y> } }"
    )
    return db


def rdf_paths(grafeo):
    """Edges of one predicate among others, for the zero-length steps of section EA."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "INSERT DATA { <urn:a> <urn:q> <urn:b> . <urn:b> <urn:q> <urn:c> . <urn:e> <urn:q> <urn:a> . <urn:d> <urn:p> 1 . GRAPH <urn:g> { <urn:z> <urn:q> <urn:a> . <urn:d> <urn:p> 2 . } }"
    )
    return db


def rdf_one_step(grafeo):
    """A self-loop, a list, literals and two graphs, for `?` and two bound ends."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "INSERT DATA { <urn:l> <urn:q> <urn:l> . <urn:l> <urn:q> <urn:m> . <urn:l> <urn:q> <urn:n> . <urn:x> <urn:q> <urn:l> . <urn:s> <urn:p> 1 . <urn:s> <urn:p> 2 . <urn:l> <urn:t> <urn:k> . <urn:m> <urn:t> <urn:k> . <urn:y> <urn:t> <urn:k> . GRAPH <urn:g> { <urn:l> <urn:q> <urn:l> . <urn:l> <urn:q> <urn:k> } GRAPH <urn:h> { <urn:l> <urn:q> <urn:k> . <urn:y> <urn:q> <urn:y> } }"
    )
    return db


def rdf_exists_in_graphs(grafeo):
    """A term's `:q` in its own graph, in the other and in the default graph."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX : <urn:> INSERT DATA { :c :q 9 . GRAPH <urn:g1> { :a :p 1 . :b :p 2 . :b :q 3 . :c :p 4 } GRAPH <urn:g2> { :a :q 5 . :d :p 6 } }"
    )
    return db


def rdf_exists_in_optionals(grafeo):
    """Pairs of an OPTIONAL a test in its FILTER reads."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX : <urn:> INSERT DATA { :a :t :k . :b :t :k . :a :p :c . :a :p :d . :b :p :c . :c :r 1 . :d :m :a }"
    )
    db.execute_sparql(
        "PREFIX : <urn:> INSERT DATA { GRAPH <urn:o> { :a :t :k . :a :p :c . :a :p :d . :c :r 1 } }"
    )
    return db


def rdf_nested(grafeo):
    """A group of each kind, for section EB."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX : <urn:> INSERT DATA { :a :t :k . :b :t :k . :a :p :c . :a :q 2 . :b :q 2 . GRAPH :g { :a :t :k } }"
    )
    return db


def rdf_per_row(grafeo):
    """The rows and the sub-queries of section EC."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX : <urn:> INSERT DATA { :a :t :k . :b :t :k . :a :p :c . :d :q :e . GRAPH :g { :c :r :e } }"
    )
    return db


def rdf_complex_paths(grafeo):
    """Paths with `?` over more than one predicate, for section ED."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "INSERT DATA { <urn:a> <urn:q> <urn:b> . <urn:b> <urn:q> <urn:c> . <urn:e> <urn:q> <urn:a> . <urn:d> <urn:p> 1 . GRAPH <urn:g> { <urn:z> <urn:q> <urn:a> . <urn:a> <urn:q> <urn:d> } }"
    )
    return db


def rdf_classes(grafeo):
    """A type assertion and a subclass chain, for a SPARQL path that starts with `a`."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX ex: <http://ex.org/> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
        "INSERT DATA { ex:rex a ex:Dog . ex:Dog rdfs:subClassOf ex:Animal . "
        "ex:Animal rdfs:subClassOf ex:Thing }"
    )
    return db


def rdf_blank(grafeo):
    """Subjects linked by IRIs to a `:q` node and (for the first) a `:r`/`:s` node, so a
    blank-node bracket in a WHERE and in an OPTIONAL is tested by the pattern alone;
    0.6.5 gave the two brackets one variable, so the OPTIONAL matched nothing."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX : <urn:> INSERT DATA { :a :p :n1 ; :r :n2 . :n1 :q 1 . :n2 :s 2 . :b :p :n3 . :n3 :q 3 }"
    )
    return db


def rdf_blank_writes(grafeo):
    """An empty RDF database for the blank-node SPARQL write cases (section NW, corpus order)."""
    return grafeo.GrafeoDB()


WRITE_FIXTURES = {
    "rdf_graphs_writes": {"DZ"},
    "writes": {
        "BR",
        "BS",
        "BU",
        "CT",
        "DB",
        "ES",
        "EU",
        "EV",
        "FA",
        "FU",
        "FV",
        "FX",
        "GA",
        "GD",
        "GE",
        "GF",
        "GM",
        "GN",
        "GL",
        "GU",
        "GW",
        "GX",
        "GY",
        "HY",
        "HZ",
        "IA",
        "KC",
        "PP",
    },
    "rdf_writes": {"DD"},
    "merges": {"CC"},
    "leads": {"CF"},
    "quoted": {"CK"},
    "list_embeddings": {"DH"},
    # CP1 runs after BB and its insert is refused, so BB reads the fixture as built
    "typed": {"BB", "CP"},
    # DS3 stores what the graph type would refuse; DS4 reads it
    "type_scope": {"DS"},
    # The rules that DT tries to add, each over this data
    "rules_over_data": {"DT"},
    # Label expressions on what a statement changes or creates
    "label_writes": {"DX"},
    # MERGEs with a null entry, run again
    "merge_nulls": {"EN"},
    # CLEAR statements on a missing graph, and a count of what is left
    "rdf_clear": {"EP"},
    # Writes that break a listed standalone type, and a read of what went in
    "listed_type": {"EP"},
    # A graph created, filled and replaced in one session
    "graph_replace": {"EQ"},
    # Writes of a node, an edge or a path to a property (0.6.3 stored ids)
    "element_writes": {"FS"},
    # Blank-node brackets in SPARQL writes, deletes refused now (corpus order)
    "rdf_blank_writes": {"NW"},
    # Writes that break or follow a changed graph type
    "altered_type": {"HT"},
}


def codegraph(grafeo):
    """A code graph for the selector plans: 200 `Graph` nodes (`i` 1 to 200, `zero: 0`);
    six `Graph:Method` nodes (`i` 1001 to 1006, 1001 to 1004 active with `zero: 1`, 1005
    and 1006 inactive with `zero: 0`), each with an `R` edge to a `Target` (`i` 1 to 6)
    and three CALLS edges to `Call` nodes (`k` 1 to 3); four `Graph:File` nodes (`i` 2001
    to 2004, active but 2004, `zero: 0`) CONTAINing Methods; USES between Methods: 1001 and 1002
    both ways, 1002 to 1003, 1003 to 1004, 1004 to itself, 1005 to 1001."""
    db = grafeo.GrafeoDB()
    db.execute("UNWIND range(1, 200) AS i INSERT (:Graph {i: i, zero: 0, w: 100 + i})")
    db.execute(
        "UNWIND range(1, 6) AS k INSERT (:Graph:Method {i: 1000 + k, active: k <= 4, "
        "zero: CASE WHEN k <= 4 THEN 1 ELSE 0 END, w: 1000 + k})-[:R {w: k}]->(:Target {i: k, w: 300 + k})"
    )
    db.execute(
        "MATCH (n:Method) UNWIND range(1, 3) AS k INSERT (n)-[:CALLS {w: k}]->(:Call {k: k, w: 400 + k})"
    )
    db.execute(
        "UNWIND range(1, 4) AS k INSERT (:Graph:File {i: 2000 + k, active: k <= 3, zero: 0, w: 2000 + k})"
    )
    for source, target, edge_type in [
        (2001, 1001, "CONTAINS"),
        (2001, 1002, "CONTAINS"),
        (2002, 1003, "CONTAINS"),
        (1001, 1002, "USES"),
        (1002, 1001, "USES"),
        (1002, 1003, "USES"),
        (1003, 1004, "USES"),
        (1004, 1004, "USES"),
        (1005, 1001, "USES"),
    ]:
        db.execute(
            f"MATCH (a {{i: {source}}}), (b {{i: {target}}}) INSERT (a)-[:{edge_type} {{w: 1}}]->(b)"
        )
    return db


def raising(grafeo):
    """`Person` nodes with a key `k` that is never 0, and in the same places, without that label,
    Hans, whose key is 0: Alix has a K and an L edge, Mia only K, Hans only L. Gus, a `Clerk`, has
    a key of 0 and no edge. `100 / a.k` raises on Hans and Gus."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:Town {name: 'Berlin'})")
    db.execute(
        "INSERT (:Person:Big {name: 'Alix', k: 2})-[:K]->(:City {name: 'Paris'})"
    )
    db.execute("INSERT (:Person {name: 'Mia', k: 5})-[:K]->(:City {name: 'Prague'})")
    db.execute("INSERT (:Robot {name: 'Hans', k: 0})-[:L]->(:Town {name: 'Rome'})")
    db.execute("INSERT (:Clerk {name: 'Gus', k: 0})")
    db.execute(
        "MATCH (a:Person {name: 'Alix'}), (t:Town {name: 'Berlin'}) INSERT (a)-[:L]->(t)"
    )
    return db


def type_scope(grafeo):
    """A graph type with a default and a required property, a graph typed by it holding Mia's
    default, and in the default graph, which it does not bind, the same label with no name."""
    db = grafeo.GrafeoDB()
    db.execute(
        "CREATE GRAPH TYPE t (NODE TYPE Person (name STRING NOT NULL DEFAULT 'Mia', age INT64))"
    )
    db.execute("CREATE GRAPH bound TYPED t")
    db.execute("INSERT (:Person {age: 1})")
    db.execute("USE GRAPH bound")
    db.execute("INSERT (:Person {age: 2})")
    db.execute("USE GRAPH default")
    return db


def altered_type(grafeo):
    """A graph type changed by Cypher's `SET` with two edge patterns and by its `ADD`, and one
    `Stop` that follows it."""
    db = grafeo.GrafeoDB()
    db.execute_cypher(
        "ALTER CURRENT GRAPH TYPE SET { (:Stop {name STRING})-[:LEG]->(:Halt), "
        "(:Halt)-[:NEAR]-(:Stop) }"
    )
    db.execute_cypher("ALTER CURRENT GRAPH TYPE ADD { (:Line {number INT64}) }")
    db.execute_cypher("CREATE (:Stop {name: 'Centraal'})")
    return db


def booleans(grafeo):
    """`T` nodes with `p` true, false and 1, and an `A` node for a query's other part."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:T {p: true}), (:T {p: false}), (:T {p: 1}), (:A {k: 1})")
    return db


def empty_with_null_keys(grafeo):
    """`A` and `B` nodes whose `k` is `[null]` or `[1]`, for lookups and joins on a key with a null."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (:A {k: [null], name: 'Alix'}), (:B {k: [null], name: 'Gus'}), (:A {k: [1], name: 'Jules'}), (:B {k: [1], name: 'Hans'})"
    )
    return db


def range_keys(grafeo):
    """`L` nodes whose `k` is a number or text that may spell one, for a range on a key."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (:L {r: 0, k: 7}), (:L {r: 1, k: 50}), (:L {r: 2, k: 1.5}), (:L {r: 3, k: '7'}), (:L {r: 4, k: '50'}), "
        "(:L {r: 5, k: '042'}), (:L {r: 6, k: '4.2e1'}), (:L {r: 7, k: 'Alix'}), (:L {r: 8, k: ''}), (:L {r: 9, k: true}), (:L {r: 10})"
    )
    return db


def rules_over_data(grafeo):
    """Data that breaks the rules the cases of section DT try to add: two `File` nodes with one
    `id`, and no required property on the `File`, the `City` or the `ROAD`."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:File {id: 1}), (:File {id: 1})")
    db.execute("INSERT (:City {size: 3})-[:ROAD]->(:City {size: 4})")
    return db


def unlabeled(grafeo):
    """Three labeled nodes and one without a label: `Message:Post` (`id` 1),
    `Message:Comment` (2), `Person` (3) and none (4), `w` 100 to 103; the person KNOWS the
    post and LIKES the unlabeled node."""
    db = grafeo.GrafeoDB()
    db.execute(
        "INSERT (:Message:Post {id: 1, w: 100}), (:Message:Comment {id: 2, w: 101}), "
        "(:Person {id: 3, w: 102}), ({id: 4, w: 103})"
    )
    db.execute("MATCH (p {id: 3}), (m {id: 1}) INSERT (p)-[:KNOWS {w: 1}]->(m)")
    db.execute("MATCH (p {id: 3}), (n {id: 4}) INSERT (p)-[:LIKES {w: 2}]->(n)")
    return db


def with_setting(grafeo, **setting):
    """A database opened with `setting`, or a plain one in a build without that setting (a
    release before it), so the cases on it show what the setting changes."""
    try:
        return grafeo.GrafeoDB(**setting)
    except TypeError as error:
        # Only the refusal of an unknown keyword that names the setting; any other TypeError
        # is a fault of the build under test.
        if not any(name in str(error) for name in setting):
            raise
        return grafeo.GrafeoDB()


def rdf_minus(grafeo):
    """Five people for the MINUS shapes of section EP: Alix flagged, Gus banned, Vincent left,
    Mia and Jules neither."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        RDF_PREFIXES
        + """INSERT DATA {
        ex:alix ex:name "Alix" ; ex:flag "yes" .
        ex:gus ex:name "Gus" ; ex:banned "yes" .
        ex:vincent ex:name "Vincent" ; ex:left "yes" .
        ex:mia ex:name "Mia" .
        ex:jules ex:name "Jules" .
        }"""
    )
    return db


def rdf_clear(grafeo):
    """A triple in the default graph and one in `urn:g1`, for the CLEAR statements of section EP."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "INSERT DATA { <urn:d> <urn:p> 0 . GRAPH <urn:g1> { <urn:a> <urn:p> 1 } }"
    )
    return db


def path_budget(grafeo):
    """A star of five leaves, opened with a path search budget of one byte, so every path
    search on it is over its budget (a build without the setting opens a plain database)."""
    db = with_setting(grafeo, path_search_budget=1)
    db.execute(
        "INSERT (c:Star {n: 0}), (c)-[:E]->(:Leaf {n: 1}), (c)-[:E]->(:Leaf {n: 2}), "
        "(c)-[:E]->(:Leaf {n: 3}), (c)-[:E]->(:Leaf {n: 4}), (c)-[:E]->(:Leaf {n: 5})"
    )
    return db


def rdf_path_budget(grafeo):
    """A chain of three `urn:q` steps, opened as `path_budget` is."""
    db = with_setting(grafeo, path_search_budget=1)
    db.execute_sparql(
        "INSERT DATA { <urn:a> <urn:q> <urn:b> . <urn:b> <urn:q> <urn:c> . <urn:c> <urn:q> <urn:d> }"
    )
    return db


def cycle_triples():
    """30 persons with an id each and up to four KNOWS links out of each, for the
    cycles of graph-bench's SPARQL twins, where each KNOWS step is `(v:KNOWS|^v:KNOWS)`."""
    triples = []
    for i in range(30):
        triples.append(f'v:p{i} a v:Person ; v:id "p{i}" .')
        for k in range(4):
            j = (i * 7 + k * 13 + 3) % 30
            if j != i:
                triples.append(f"v:p{i} v:KNOWS v:p{j} .")
    return " ".join(triples)


def rdf_cycles(grafeo):
    """The cycle triples (see `cycle_triples`) in the default graph."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX v: <http://graph-bench.example/v/> INSERT DATA { "
        + cycle_triples()
        + " }"
    )
    return db


def rdf_cycles_in_a_graph(grafeo):
    """The cycle triples (see `cycle_triples`) in the named graph `<urn:g>` only."""
    db = grafeo.GrafeoDB()
    db.execute_sparql(
        "PREFIX v: <http://graph-bench.example/v/> INSERT DATA { GRAPH <urn:g> { "
        + cycle_triples()
        + " } }"
    )
    return db


def rdf_sort_limit(grafeo):
    """20,000 subjects with one integer each, in descending order, under a per-query memory
    limit of 1 MiB: the pattern fits, a full sort of it does not. Loaded in statements of
    1,000 triples, each well under the limit."""
    db = grafeo.GrafeoDB(query_memory_limit=1 << 20)
    for start in range(0, 20_000, 1_000):
        triples = " ".join(
            f"<urn:s{i}> <urn:v> {20_000 - i} ." for i in range(start, start + 1_000)
        )
        db.execute_sparql(f"INSERT DATA {{ {triples} }}")
    return db


# Where the file fixtures write; the run removes it once their databases are closed.
SCRATCH = tempfile.TemporaryDirectory(prefix="difftest-")


def sort_spill(grafeo):
    """An empty file database under a per-query memory limit of 1 MiB, so a sort past it
    spills (an in-memory database spills nothing)."""
    path = os.path.join(SCRATCH.name, "sort.grafeo")
    return grafeo.GrafeoDB(path, query_memory_limit=1 << 20)


def index_graphs(grafeo):
    """An index `by_name` on `Person.name` in the default graph; in graph `floria` an index of
    the same name, then dropped, and `city_name` on `City.name` (a build that refuses the same
    name in a second graph goes on without it)."""
    db = grafeo.GrafeoDB()
    db.execute("INSERT (:Person {name: 'Alix'})")
    db.execute("CREATE INDEX by_name FOR (p:Person) ON (p.name)")
    db.execute("CREATE GRAPH floria")
    db.execute("USE GRAPH floria")
    db.execute("INSERT (:Person {name: 'Gus'}), (:City {name: 'Amsterdam'})")
    for statement in [
        "CREATE INDEX by_name FOR (p:Person) ON (p.name)",
        "DROP INDEX by_name",
    ]:
        try:
            db.execute(statement)
        except Exception:  # noqa: BLE001 (an older build's refusal is part of what EP22 shows)
            pass
    db.execute("CREATE INDEX city_name FOR (c:City) ON (c.name)")
    db.execute("USE GRAPH default")
    return db


def listed_type(grafeo):
    """#764's steps up to the graph type: a standalone node type `A` with a FLOAT64 `h`, a row
    of it, and a graph type that lists it."""
    db = grafeo.GrafeoDB()
    db.execute("CREATE NODE TYPE A (h FLOAT64)")
    db.execute("INSERT (:A {k: 1, h: 1.5e0})")
    db.execute("CREATE GRAPH TYPE t (NODE TYPE A)")
    return db


def string_id_square(grafeo):
    """Section FD's square: 200 people (`id` and `n` their number), each who knows 4 and
    follows 12 others, drawn as `early_checks.rs` draws them, and an odd person with the
    string id 'x' and no `n`, who knows person 3 and follows no one, so lies on no square."""
    db = grafeo.GrafeoDB()
    db.execute("UNWIND range(0, 199) AS i INSERT (:Person {id: i, n: i})")
    state = 17
    edges = {"KNOWS": [], "FOLLOWS": []}
    for i in range(200):
        for kind, count in (("KNOWS", 4), ("FOLLOWS", 12)):
            for _ in range(count):
                state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
                edges[kind].append([i, (state >> 33) % 200])
    for kind, pairs in edges.items():
        db.execute(
            f"UNWIND {pairs} AS p MATCH (a:Person {{n: p[0]}}), (b:Person {{n: p[1]}}) "
            f"INSERT (a)-[:{kind}]->(b)"
        )
    db.execute("MATCH (a:Person {n: 3}) INSERT (:Person {id: 'x'})-[:KNOWS]->(a)")
    return db


FIXTURES = {
    "rdf": rdf,
    "rdf_writes": rdf_writes,
    "rdf_complex_paths": rdf_complex_paths,
    "rdf_per_row": rdf_per_row,
    "rdf_nested": rdf_nested,
    "rdf_one_step": rdf_one_step,
    "rdf_exists_in_graphs": rdf_exists_in_graphs,
    "rdf_exists_in_optionals": rdf_exists_in_optionals,
    "rdf_graphs": rdf_graphs,
    "rdf_paths": rdf_paths,
    "rdf_graphs_writes": rdf_graphs,
    "social": social,
    "chain": chain,
    "empty": empty,
    "writes": writes,
    "labels": labels,
    "labels_indexed": labels_indexed,
    "labels_compacted": labels_compacted,
    "search": search,
    "list_embeddings": list_embeddings,
    "typed": typed,
    "mixed": mixed,
    "mixed_indexed": mixed_indexed,
    "procedures": procedures,
    "loops": loops,
    "merges": merges,
    "weighted": weighted,
    "decimal_weights": decimal_weights,
    "leads": leads,
    "quoted": quoted,
    "graphs": graphs,
    "codegraph": codegraph,
    "unlabeled": unlabeled,
    "raising": raising,
    "type_scope": type_scope,
    "altered_type": altered_type,
    "rules_over_data": rules_over_data,
    "label_mix": label_mix,
    "label_writes": label_writes,
    "merge_nulls": merge_nulls,
    "booleans": booleans,
    "range_keys": range_keys,
    "empty_with_null_keys": empty_with_null_keys,
    "per_call": empty,
    "rdf_minus": rdf_minus,
    "rdf_clear": rdf_clear,
    "path_budget": path_budget,
    "rdf_path_budget": rdf_path_budget,
    "rdf_sort_limit": rdf_sort_limit,
    "rdf_cycles": rdf_cycles,
    "rdf_cycles_in_a_graph": rdf_cycles_in_a_graph,
    "sort_spill": sort_spill,
    "index_graphs": index_graphs,
    "listed_type": listed_type,
    "string_id_square": string_id_square,
    "graph_replace": empty,
    "element_writes": social,
    "rdf_classes": rdf_classes,
    "rdf_blank": rdf_blank,
    "rdf_blank_writes": rdf_blank_writes,
}

CASES: list[Case] = []


def case(
    case_id: str,
    query: str,
    languages: tuple[str, ...] = BOTH,
    fixture: str = "social",
    ordered: bool = False,
    params: dict | None = None,
) -> None:
    pairs = tuple((params or {}).items())
    CASES.append(Case(case_id, query, languages, fixture, ordered, pairs))


def ordered(
    case_id: str,
    query: str,
    languages: tuple[str, ...] = BOTH,
    fixture: str = "social",
    params: dict | None = None,
):
    case(case_id, query, languages, fixture, ordered=True, params=params)


# The cases, one per line.
# fmt: off

# A: nodes and edges returned through ORDER BY, LIMIT, SKIP and DISTINCT
ordered("A1", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN r ORDER BY r.since")
ordered("A2", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN r ORDER BY r.since DESC LIMIT 2")
ordered("A3", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN r ORDER BY r.since SKIP 2")
ordered("A4", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN r ORDER BY r.since SKIP 1 LIMIT 2")
case("A5", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN r SKIP 1 LIMIT 2")
ordered("A6", "MATCH (a:Person)-[r]->(b) RETURN DISTINCT type(r) AS t ORDER BY t")
ordered("A7", "MATCH (a:Person)-[r]->(b) RETURN DISTINCT r ORDER BY r.w")
ordered("A8", "MATCH (a:Person)-[r]->(b) RETURN a, r, b ORDER BY r.w LIMIT 3")
ordered("A9", "MATCH p = (a:Person)-[:KNOWS]->(b) RETURN p ORDER BY a.name LIMIT 2")
ordered("A10", "MATCH (a:Person) RETURN a ORDER BY a.age DESC SKIP 1 LIMIT 2")
ordered("A11", "MATCH (a:Person)-[r]->(b) RETURN r ORDER BY type(r), r.w")
ordered("A12", "MATCH (a:Person)-[r]->(b) RETURN r, b ORDER BY b.name, r.w")
ordered("A13", "MATCH (a:Person)-[r*1..2]->(b) RETURN r ORDER BY size(r), b.name, a.name LIMIT 3")
ordered("A14", "MATCH (a:Person)-[r*1..2]->(b) RETURN DISTINCT b ORDER BY b.name")
ordered("A15", "MATCH (a:Person) RETURN a.name AS n, a ORDER BY n LIMIT 2")
ordered("A16", "MATCH (a:Person)-[r]->(b) RETURN r ORDER BY r.w DESC SKIP 7")
case("A17", "MATCH (a:Person)-[r]->(b) RETURN DISTINCT r SKIP 0 LIMIT 100")
case("A18", "MATCH (a:Person)-[r]->(b) RETURN r LIMIT 0")
case("A19", "MATCH (a:Person)-[r]->(b) RETURN r SKIP 100")

# B: nodes and edges through ORDER BY, LIMIT, SKIP and DISTINCT before RETURN, then a
# property read or a later pattern
case("B1", "MATCH (a:Person)-[r:KNOWS]->(b) WITH r ORDER BY r.since DESC LIMIT 2 RETURN r.w AS w, r.since AS s, type(r) AS t", CYPHER)
case("B2", "MATCH (a:Person) WITH a ORDER BY a.age SKIP 1 LIMIT 2 MATCH (a)-[:KNOWS]->(b) RETURN a.name, b.name", CYPHER)
case("B3", "MATCH (a:Person)-[r]->(b) WITH DISTINCT r RETURN r.w AS w", CYPHER)
case("B4", "MATCH (a:Person)-[r]->(b) WITH r, b ORDER BY r.w SKIP 2 RETURN r.w, b.name", CYPHER)
ordered("B5", "MATCH (a:Person)-[r]->(b) LET x = r RETURN x.w AS w ORDER BY w", GQL)
ordered("B6", "MATCH (a:Person)-[r]->(b) LET x = r RETURN x ORDER BY x.w", GQL)
case("B7", "MATCH (a:Person)-[r]->(b) WITH r AS e ORDER BY e.w LIMIT 3 RETURN e.w, type(e)", CYPHER)
case("B8", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY r.w LIMIT 3 MATCH ()-[r]->(c) RETURN r.w, c.name", CYPHER)
case("B9", "MATCH (a:Person) WITH a ORDER BY a.name LIMIT 1 MATCH (a)-[r]->(x) RETURN type(r) AS t, x.name AS n", CYPHER)
case("B10", "MATCH (a:Person)-[r]->(b) WITH r, a ORDER BY a.name RETURN startNode(r).name AS s, endNode(r).name AS e", CYPHER)
ordered("B11", "MATCH (a:Person)-[r]->(b) FILTER r.w > 2 RETURN r.w ORDER BY r.w", GQL)
case("B12", "MATCH (a:Person)-[r]->(b) WITH DISTINCT a RETURN a.w AS w, a.name AS n", CYPHER)
case("B13", "MATCH (a:Person)-[r]->(b) WITH r SKIP 1 RETURN r.w AS w, type(r) AS t", CYPHER)
case("B14", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY r.w DESC LIMIT 2 RETURN r", CYPHER)
case("B15", "MATCH (a:Person)-[r]->(b) WITH a, r ORDER BY r.w LIMIT 4 RETURN a.name, r.w, type(r)", CYPHER)
case("B16", "MATCH (a:Person)-[r]->(b) WITH collect(r) AS rs UNWIND rs AS x RETURN x.w AS w", CYPHER)
ordered("B17", "MATCH (a:Person)-[r]->(b) LET x = r LET y = x.w RETURN y ORDER BY y", GQL)

# C: set operations
case("C1", "MATCH (a:Person) RETURN a.name AS n UNION MATCH (c:City) RETURN c.name AS n")
case("C2", "MATCH (a:Person) RETURN a AS x UNION MATCH (c:City) RETURN c AS x")
case("C3", "MATCH ()-[r:KNOWS]->() RETURN r AS x UNION ALL MATCH ()-[r:LIVES_IN]->() RETURN r AS x")
case("C4", "MATCH (a:Person) RETURN a AS x UNION ALL MATCH ()-[r:LIVES_IN]->() RETURN r AS x")
case("C5", "MATCH ()-[x:KNOWS]->() RETURN x UNION ALL MATCH (x:City) RETURN x")
case("C6", "MATCH (a:Person) WHERE a.age > 30 RETURN a AS x UNION MATCH (c:City) RETURN c AS x UNION MATCH ()-[r:LIVES_IN]->() RETURN r AS x")
case("C7", "MATCH (a:Person)-[r*1..2]->(b) WHERE a.name = 'Jules' RETURN r UNION ALL MATCH ()-[r:LIVES_IN]->() RETURN r")
case("C8", "MATCH (a:Person)-[]->(b) RETURN a EXCEPT ALL MATCH (a:Person {name: 'Alix'}) RETURN a", GQL)
case("C9", "MATCH (a:Person)-[]->(b) RETURN a INTERSECT ALL MATCH (a:Person)-[:KNOWS]->(b) RETURN a", GQL)
case("C10", "UNWIND [1, 2, 2, 3, null] AS x RETURN x EXCEPT UNWIND [2, null] AS x RETURN x", GQL, "empty")
case("C11", "UNWIND [1, 2, 2, 3] AS x RETURN x INTERSECT ALL UNWIND [2, 2, 2, 4] AS x RETURN x", GQL, "empty")
case("C12", "MATCH (a:Person {name: 'Mia'}) RETURN a OTHERWISE MATCH (c:City) RETURN c AS a", GQL)
case("C13", "CALL { MATCH (a:Person) RETURN a AS x UNION MATCH (c:City) RETURN c AS x } RETURN x.name AS n", CYPHER)
case("C14", "MATCH (a:Person) WHERE a.age > 30 RETURN a.name AS n, a AS x UNION MATCH (a:Person) WHERE a.age < 30 RETURN a.name AS n, a AS x")
case("C16", "MATCH (a:Person)-[r]->(b) RETURN r, a UNION ALL MATCH (a:Person)-[r]->(b) RETURN r, b AS a")
case("C17", "MATCH (a:Person)-[:KNOWS]->(b) | (a:Person)-[:LIVES_IN]->(b) RETURN a.name, b.name", GQL)
case("C18", "MATCH (a:Person) WHERE a.name = 'Alix' RETURN a UNION ALL MATCH (a:Person) WHERE a.name = 'Alix' RETURN a")
case("C19", "MATCH (a:Person) WHERE a.name = 'Alix' RETURN a UNION MATCH (a:Person) WHERE a.name = 'Alix' RETURN a")
case("C20", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN a, r EXCEPT MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN a, r", GQL)
case("C21", "MATCH (a:Person) RETURN a.name AS n EXCEPT MATCH (a:Person) WHERE a.age > 29 RETURN a.name AS n", GQL)
case("C22", "MATCH (a:Person) WHERE a.age > 100 RETURN a.name AS n OTHERWISE MATCH (c:City) RETURN c.name AS n", GQL)
case("C23", "MATCH (a:Person)-[r]->(b) WHERE r.w < 3 RETURN r UNION MATCH (a:Person)-[r]->(b) WHERE r.w > 1 RETURN r")
case("C24", "MATCH (x:Person {name: 'Gus'}) RETURN x UNION ALL MATCH ()-[x:KNOWS]->() WHERE x.w = 1 RETURN x UNION ALL MATCH (x:City {name: 'Paris'}) RETURN x")
case("C25", "MATCH (a:Person) RETURN a.w AS w UNION ALL MATCH ()-[r:KNOWS]->() RETURN r.w AS w")

# D: sort keys that are not returned, and sort keys on aliases
ordered("D1", "MATCH (a:Person) RETURN a AS x ORDER BY x.age")
ordered("D2", "MATCH (a:Person) RETURN a.name AS n ORDER BY n")
ordered("D3", "MATCH (a:Person) RETURN a.name AS n ORDER BY a.age DESC")
ordered("D4", "MATCH (a:Person)-[r]->(b) RETURN a AS x, b AS y ORDER BY x.age, y.name")
ordered("D5", "MATCH (a:Person) RETURN DISTINCT a AS x ORDER BY x.name")
ordered("D6", "MATCH (a:Person) RETURN a AS x ORDER BY x.age SKIP 1 LIMIT 2")
ordered("D7", "MATCH (a:Person) RETURN a.age AS g, count(*) AS c ORDER BY g")
ordered("D8", "MATCH (a:Person)-[r]->(b) RETURN r AS e, b.name AS n ORDER BY e.w DESC, n")
ordered("D9", "MATCH (a:Person) RETURN a.name AS n ORDER BY toLower(n)")
ordered("D10", "MATCH (a:Person) RETURN a AS x ORDER BY labels(x)[0], x.name")
ordered("D11", "MATCH (a:Person)-[r]->(b) RETURN type(r) AS t ORDER BY r.w")
ordered("D12", "MATCH (a:Person) RETURN a.name ORDER BY a.age")
ordered("D13", "MATCH (a:Person) RETURN a ORDER BY a.age DESC LIMIT 1")
case("D14", "MATCH (a:Person) WITH a AS x ORDER BY x.age RETURN x.name AS n", CYPHER)
ordered("D15", "MATCH (a:Person) RETURN a.name AS n, a.age AS g ORDER BY g DESC, n")
ordered("D16", "MATCH (a:Person) RETURN a AS x ORDER BY x.age DESC, x.name LIMIT 3")
ordered("D17", "MATCH (a:Person)-[r]->(b) RETURN r AS e ORDER BY e.w, e.since LIMIT 4")
ordered("D18", "MATCH (a:Person) RETURN a AS x, a.name AS n ORDER BY x.age")
ordered("D19", "MATCH (a:Person) RETURN a AS x ORDER BY x.w")
ordered("D20", "MATCH (a:Person)-[r]->(b) RETURN DISTINCT r AS e ORDER BY e.w LIMIT 2")
ordered("D21", "MATCH (a:Person) RETURN a AS x ORDER BY x.age + 1")
ordered("D22", "MATCH (a:Person) RETURN a.name AS n, a AS x ORDER BY x.age SKIP 2")

# E: properties and ids read after a node or edge went through ORDER BY, LIMIT, SKIP
# or DISTINCT
for case_id, query in [
    ("E1", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY type(r), r.w LIMIT 3 RETURN r.w AS w"),
    ("E2", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY toString(r.w) LIMIT 3 RETURN r.w AS w"),
    ("E3", "MATCH (a:Person) WITH a ORDER BY a.age DESC LIMIT 2 RETURN a.w AS w, a.name AS n"),
    ("E4", "MATCH (a:Person)-[r]->(b) WITH a, r ORDER BY toString(r.w) RETURN r.w AS w, a.name AS n"),
    ("E5", "MATCH (a:Person) WITH a ORDER BY a.name SKIP 1 RETURN a.w AS w, a.name AS n"),
    ("E6", "MATCH p = (a:Person)-[:KNOWS]->(b) WITH p, a ORDER BY a.name LIMIT 2 RETURN [n IN nodes(p) | n.w] AS ws"),
    ("E7", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY r.w LIMIT 3 RETURN id(r) AS i, r.w AS w"),
    ("E8", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY r.w LIMIT 2 RETURN properties(r) AS p"),
    ("E9", "MATCH (a:Person)-[r:KNOWS]->(b) WITH r ORDER BY r.w DESC RETURN r.since AS s, r.w AS w"),
    ("E10", "MATCH (a:Person)-[r]->(b) WITH DISTINCT r, b ORDER BY b.name LIMIT 4 RETURN r.w AS w, b.w AS bw"),
    ("E11", "MATCH (a:Person)-[r]->(b) WITH r, a ORDER BY a.age, r.w SKIP 1 LIMIT 3 RETURN r.w AS w, a.w AS aw"),
    ("E12", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY r.w LIMIT 3 MATCH (x)-[r]->(y) RETURN x.w AS xw, y.name AS y"),
    ("E13", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY labels(startNode(r))[0], r.w LIMIT 2 RETURN r.w AS w"),
    ("E14", "MATCH (a:Person)-[r]->(b) WITH b ORDER BY b.name LIMIT 3 RETURN b.w AS w, b.name AS n"),
    ("E15", "MATCH (a:Person)-[r]->(b) WITH r ORDER BY r.w DESC SKIP 5 RETURN keys(r) AS k, r.w AS w"),
]:
    case(case_id, query, CYPHER)
ordered("E16", "MATCH (a:Person)-[r]->(b) RETURN r.w AS w, a.w AS aw ORDER BY r.w SKIP 2 LIMIT 3")
ordered("E17", "MATCH (a:Person)-[r]->(b) RETURN DISTINCT a.w AS aw, b.w AS bw ORDER BY aw, bw")

# F: cuts across row batches
ordered("F1", "MATCH (n:N) RETURN n.i ORDER BY n.i SKIP 2046 LIMIT 5", fixture="chain")
ordered("F2", "MATCH (n:N) RETURN n.i ORDER BY n.i DESC LIMIT 3", fixture="chain")
ordered("F3", "MATCH (n:N) RETURN n ORDER BY n.i SKIP 4998", fixture="chain")
ordered("F4", "MATCH (n:N)-[r]->(m) RETURN r ORDER BY r.k SKIP 2047 LIMIT 3", fixture="chain")
ordered("F5", "MATCH (n:N) RETURN DISTINCT n.m AS m ORDER BY m", fixture="chain")
ordered("F6", "MATCH (n:N)-[r]->(m) WHERE r.k % 1000 = 0 RETURN r ORDER BY r.k", fixture="chain")
case("F7", "MATCH (n:N) RETURN count(*) AS c", fixture="chain")
case("F8", "MATCH (n:N) WITH n ORDER BY n.i DESC LIMIT 3 MATCH (n)<-[r]-(p) RETURN n.i, r.k, p.i", CYPHER, "chain")
case("F9", "UNWIND range(1, 5000) AS i RETURN i SKIP 2047 LIMIT 3", fixture="empty")
ordered("F10", "MATCH (n:N) RETURN n.i AS i ORDER BY i LIMIT 2050", fixture="chain")
ordered("F11", "MATCH (n:N)-[r]->(m) RETURN DISTINCT r ORDER BY r.k LIMIT 2", fixture="chain")
case("F12", "MATCH (n:N) RETURN n SKIP 2047 LIMIT 2", fixture="chain")
case("F13", "MATCH (n:N)-[r]->(m) RETURN r SKIP 4997", fixture="chain")
case("F14", "MATCH (n:N)-[r]->(m) WITH r SKIP 4990 RETURN r.k AS k", CYPHER, "chain")
case("F15", "MATCH (n:N) WITH n ORDER BY n.i SKIP 2045 LIMIT 5 RETURN n.i AS i, n.m AS m", CYPHER, "chain")
ordered("F16", "MATCH (n:N) RETURN n.m AS m, count(*) AS c ORDER BY m", fixture="chain")

# G: values of different types in one column
ordered("G1", "UNWIND [3, 'a', 2.5, null, true, [1, 2], {k: 1}] AS x RETURN x ORDER BY x", fixture="empty")
ordered("G2", "UNWIND [3, 'a', 2.5, null, true, [1, 2], {k: 1}] AS x RETURN x ORDER BY x DESC LIMIT 3", fixture="empty")
case("G3", "UNWIND [1, 1, 1.0, '1', null, null, true] AS x RETURN DISTINCT x", fixture="empty")
case("G4", "UNWIND [1, 'a', 2.5, null] AS x RETURN x SKIP 1 LIMIT 2", fixture="empty")
case("G5", "UNWIND [1, 'a', null] AS x RETURN x EXCEPT UNWIND ['a'] AS x RETURN x", GQL, "empty")
ordered("G6", "UNWIND range(1, 3000) AS i RETURN CASE WHEN i % 2 = 0 THEN i ELSE toString(i) END AS v ORDER BY i LIMIT 3", fixture="empty")
case("G7", "UNWIND range(1, 3000) AS i WITH CASE WHEN i < 2500 THEN i ELSE 'x' END AS v RETURN v SKIP 2498 LIMIT 3", CYPHER, "empty")
ordered("G8", "UNWIND range(1, 3000) AS i RETURN CASE WHEN i > 2048 THEN 'late' ELSE i END AS v ORDER BY i DESC LIMIT 2", fixture="empty")
ordered("G9", "UNWIND [date('2024-01-02'), date('2023-05-06')] AS d RETURN d ORDER BY d", fixture="empty")
ordered("G10", "UNWIND [1, 2, 3] AS x RETURN x, CASE WHEN x = 2 THEN 'two' ELSE x END AS y ORDER BY x DESC SKIP 1", fixture="empty")
case("G11", "UNWIND range(1, 3000) AS i RETURN DISTINCT CASE WHEN i > 2048 THEN 'late' ELSE i % 3 END AS v", fixture="empty")
ordered("G12", "UNWIND range(1, 5) AS i RETURN i, i * 1.5 AS f ORDER BY f DESC LIMIT 2", fixture="empty")

# H: GQL FOR and LET with ordering
ordered("H1", "FOR x IN [3, 1, 2] RETURN x ORDER BY x LIMIT 2", GQL, "empty")
ordered("H2", "MATCH (a:Person) LET n = a.name RETURN n ORDER BY n SKIP 1 LIMIT 2", GQL)
ordered("H3", "MATCH (a:Person) LET b = a RETURN b ORDER BY b.age LIMIT 2", GQL)

# I: RETURN * with ORDER BY
ordered("I1", "MATCH (a:Person)-[r:LIVES_IN]->(c) RETURN * ORDER BY r.years")
ordered("I2", "MATCH (a:Person)-[r:LIVES_IN]->(c) RETURN * ORDER BY a.name LIMIT 1")

# J: aggregation over nodes and edges; J4 to J6: a grouped aggregate skips null operands,
#    also the first one of a group
ordered("J1", "MATCH (a:Person)-[r]->(b) RETURN b.name AS n, count(r) AS c ORDER BY c DESC, n")
case("J2", "MATCH (a:Person)-[r]->(b) RETURN r, count(*) AS c")
case("J3", "MATCH (a:Person)-[r]->(b) RETURN collect(r.w) AS ws")
case("J4", "UNWIND [null, 3, 1] AS x RETURN 0 AS g, min(x) AS a, max(x) AS b")
case("J5", "UNWIND [null, 3] AS x RETURN 0 AS g, sample(x) AS s")
case("J6", "UNWIND [null, 19, 3] AS x RETURN 0 AS g, collect(x) AS xs, collect(DISTINCT x) AS ds")
# J7 to J14: values beside a computed group key or aggregate operand keep their kind (they
# were copied through as nodes, so strings, floats, booleans, lists, maps and paths became 0)
case("J7", "MATCH (a:Person) WITH a.name AS name, a.age AS age RETURN age % 2 AS odd, collect(name) AS names")
case("J8", "MATCH (a:Person) WITH a.name AS name, a.age AS age RETURN name, sum(age * 2) AS doubled")
case("J9", "MATCH (a:Person) WITH a.age / 16.0 AS share, a.age > 30 AS senior, [a.name, a.age] AS pair, {age: a.age} AS info RETURN 0 AS g, collect(share) AS shares, collect(senior) AS seniors, collect(pair) AS pairs, collect(info) AS infos")
case("J10", "MATCH (a:Person) WITH a.name AS name, a.age AS age RETURN count(DISTINCT name) AS names, max(name) AS last, sum(age * 2) AS doubled")
case("J11", "UNWIND [2.5, 3.5] AS x RETURN 0 AS g, collect(x) AS xs, sum(x) AS total")
case("J12", "MATCH (a:Person) WITH a.name AS name, a.age AS age WITH age % 2 AS odd, collect(name) AS names RETURN odd, names")
case("J13", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN a.age % 2 AS odd, collect(r) AS rs, collect(b) AS bs, sum(r.w * 2) AS doubled")
case("J14", "MATCH p = (a:Person)-[:KNOWS]->(b) RETURN a.age % 2 AS odd, collect(p) AS ps")
# J15: a count of a variable from before a chain of two hops counts its values, skipping nulls
# (it counted the chain's paths, so an OPTIONAL MATCH's nulls too)
case("J15", "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(t:City) MATCH (p)-[:KNOWS]->(f)-[:KNOWS]->(g) RETURN count(t) AS n")

# K: variables bound before a later pattern, and values through a later MATCH
for case_id, query, languages in [
    ("K1", "MATCH ()-[r]->() MATCH (x)-[r]->(y) RETURN r.w AS w, x.name AS x, y.name AS y", BOTH),
    ("K2", "MATCH (a)-[r]->(b) MATCH (a)-[r]->(c) RETURN r.w AS w, c.name AS c", BOTH),
    ("K3", "MATCH (a)-[r]->(b) MATCH (x)<-[r]-(y) RETURN r.w AS w, x.name AS x, y.name AS y", BOTH),
    ("K4", "MATCH (a)-[r]->(b) MATCH (x)-[r]-(y) RETURN r.w AS w, x.name AS x", BOTH),
    ("K5", "MATCH ()-[r:KNOWS]->() MATCH ()-[r:LIVES_IN]->() RETURN count(*) AS n", BOTH),
    ("K6", "MATCH ()-[r]->() MATCH (x)-[r {w: 3}]->(y) RETURN x.name AS x", BOTH),
    ("K7", "MATCH ()-[r]->() CALL { WITH r MATCH (x)-[r]->(y) RETURN y.name AS t } RETURN r.w AS w, t", BOTH),
    ("K8", "MATCH ()-[r]->() CALL { WITH * MATCH (x)-[r]->(y) RETURN y.name AS t } RETURN r.w AS w, t", BOTH),
    ("K9", "MATCH (a)-->(b) CALL { WITH a, b MATCH (b)-->(a) RETURN count(*) AS c } RETURN a.name AS a, b.name AS b, c", BOTH),
    ("K10", "MATCH (a:Person) MATCH (c:City) RETURN a.name AS n, a.w AS w, c.name AS c", BOTH),
    ("K11", "MATCH ()-[r:KNOWS]->() MATCH (c:City) RETURN r.w AS w, c.name AS c", BOTH),
    ("K12", "MATCH ()-[r:KNOWS]->() MATCH (c:City) WHERE r.w > 2 RETURN r.w AS w, c.name AS c", BOTH),
    ("K13", "MATCH (a:Person) MATCH (a)-[:LIVES_IN]->(c) RETURN a.w AS w, c.w AS cw", BOTH),
    ("K14", "MATCH (a:Person) WITH a MATCH (b:Person) WHERE a.age < b.age RETURN a.name AS a, b.name AS b", BOTH),
    ("K15", "MATCH (a:Person)-[r:KNOWS]->(b) MATCH (c:City) RETURN a.w AS aw, r.w AS rw, b.w AS bw, c.w AS cw", BOTH),
    ("K16", "MATCH (a:Person) MATCH (b:Person) RETURN count(*) AS n", BOTH),
    ("K17", "MATCH (a:Person) MATCH (c:City) RETURN a, c ORDER BY a.name, c.name LIMIT 4", BOTH),
    ("K18", "MATCH ()-[r:KNOWS]->() MATCH (c:City) RETURN r ORDER BY r.w, c.name LIMIT 3", BOTH),
    ("K19", "MATCH (a:Person) MATCH p = (a)-[:KNOWS*1..2]->(b) RETURN a.name AS a, length(p) AS l, b.w AS bw", BOTH),
    ("K20", "MATCH ()-[r:KNOWS]->() MATCH p = (x:Person {name: 'Mia'})-->(y) RETURN r.w AS w, y.name AS y", BOTH),
    ("K21", "MATCH (a:Person) MATCH (c:City) RETURN sum(a.w) AS s, count(a.w) AS n", BOTH),
    ("K22", "UNWIND [1, 2] AS k MATCH (a:Person {name: 'Jules'}) RETURN k, a.w AS w", BOTH),
    ("K23", "MATCH (a:Person {name: 'Jules'}) WITH a MATCH (c:City {name: 'Paris'}) RETURN a.w AS w, c.w AS cw", BOTH),
    ("K24", "MATCH (a:Person)-[r]->(b) MATCH (a)-[s]->(c) WHERE r <> s RETURN r.w AS rw, s.w AS sw", BOTH),
    ("K25", "MATCH (a)-[r*1..2]->(b) MATCH (x)-[r*1..2]->(y) RETURN count(*) AS n", BOTH),
    ("K26", "MATCH (a)-[r]->(b)-[r]->(c) RETURN count(*) AS n", BOTH),
    ("K27", "MATCH ()-[r]->() OPTIONAL MATCH (x)-[r:KNOWS]->(y) RETURN r.w AS w, y.name AS y", BOTH),
    ("K28", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) RETURN a.name AS n, c.name AS c", BOTH),
    ("K29", "MATCH (a:Person) MATCH (b:Person) WHERE id(a) < id(b) RETURN count(*) AS n", BOTH),
    ("K30", "MATCH (a:Person)-[r:KNOWS]->(b) MATCH (b)-[s:LIVES_IN]->(c) RETURN a.name AS a, r.w AS rw, s.w AS sw, c.w AS cw", BOTH),
    ("K31", "MATCH (a:Person) MATCH (c:City) WITH a, c ORDER BY a.name, c.name LIMIT 3 RETURN a.w AS w, c.w AS cw", CYPHER),
    ("K32", "MATCH (a:Person) MATCH (c:City) RETURN DISTINCT a.w AS w", BOTH),
]:
    case(case_id, query, languages)
case("K40", "MATCH (a:N) WHERE a.i < 3 MATCH (b:N) WHERE b.i >= 4990 RETURN a.i AS ai, b.i AS bi, b.k AS bk", fixture="chain")
case("K41", "MATCH (a:N) WHERE a.i < 1 MATCH (b:N) RETURN count(*) AS n, sum(b.i) AS s", fixture="chain")
case("K42", "MATCH ()-[r:NEXT]->() WHERE r.k < 3 MATCH (b:N) WHERE b.i < 2 RETURN r.k AS k, r.i AS ri, b.i AS i", fixture="chain")
case("K43", "MATCH ()-[r:NEXT]->() WHERE r.k < 2100 MATCH (b:N {i: 7}) RETURN count(r.k) AS n, sum(r.k) AS s, count(r.i) AS ri", fixture="chain")
# A null bound edge, node or edge list matches nothing, and OPTIONAL MATCH keeps its row
case("K44", "MATCH (a:Person) OPTIONAL MATCH (a)-[r:LIVES_IN]->() MATCH (x)-[r]-(y) RETURN a.name AS a, x.name AS x, y.name AS y")
case("K45", "MATCH (a:Person) OPTIONAL MATCH (a)-[r:LIVES_IN]->() OPTIONAL MATCH (x)-[r]->(y) RETURN a.name AS a, y.name AS y")
case("K46", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) MATCH (x)-[:LIVES_IN]->(c) RETURN a.name AS a, x.name AS x")
case("K47", "MATCH (a:Person) OPTIONAL MATCH (a)-[r:KNOWS*2]->() MATCH (x)-[r:KNOWS*2]->(y) RETURN a.name AS a, y.name AS y")

# L: ORDER BY across types, NaN and nulls, top-K and percentiles
for case_id, query, languages, fixture in [
    ("L1", "UNWIND [3, 'a', 2.5, true, null, [1], {k: 1}] AS x RETURN x ORDER BY x", BOTH, "social"),
    ("L2", "UNWIND [3, 'a', 2.5, true, null, [1], {k: 1}] AS x RETURN x ORDER BY x DESC", BOTH, "social"),
    ("L3", "MATCH (n) RETURN n.w AS w ORDER BY w", BOTH, "social"),
    ("L4", "MATCH (n) RETURN n.w AS w ORDER BY w DESC", BOTH, "social"),
    ("L5", "MATCH (n) RETURN n.w AS w ORDER BY w DESC NULLS LAST", GQL, "social"),
    ("L6", "MATCH (n) RETURN n.w AS w ORDER BY w ASC NULLS FIRST", GQL, "social"),
    ("L7", "MATCH (n) RETURN n.name AS n2, n.w AS w ORDER BY w DESC NULLS LAST, n2 LIMIT 3", GQL, "social"),
    ("L8", "MATCH (a:Person) RETURN a.name AS n ORDER BY a.age DESC", BOTH, "social"),
    ("L9", "MATCH (a:Person)-[r]->(b) RETURN type(r) AS t, r.w AS w ORDER BY t DESC, w", BOTH, "social"),
    ("L10", "UNWIND [1, 0.0 / 0.0, -1, 1.0 / 0.0] AS x RETURN x ORDER BY x", BOTH, "social"),
    ("L11", "MATCH (n) RETURN labels(n) AS l, n.name AS n2 ORDER BY l, n2", BOTH, "social"),
    ("L12", "MATCH (n) WITH n ORDER BY n.w DESC LIMIT 3 RETURN n.name AS n2", CYPHER, "social"),
    ("L13", "MATCH (n) RETURN n.w AS w ORDER BY w DESC LIMIT 2", BOTH, "social"),
    ("L14", "MATCH (n:N) RETURN n.i AS i ORDER BY i DESC LIMIT 3", BOTH, "chain"),
    ("L15", "MATCH (n:N) RETURN n.i AS i, n.m AS m ORDER BY m DESC, i LIMIT 5", BOTH, "chain"),
    ("L16", "MATCH (n:N) WHERE n.i < 10 RETURN percentileCont(n.i, 0.5) AS p, percentileDisc(n.i, 0.5) AS d", BOTH, "chain"),
    ("L17", "MATCH ()-[r:NEXT]->() RETURN r.k AS k ORDER BY k DESC SKIP 10 LIMIT 3", BOTH, "chain"),
    ("L18", "UNWIND range(1, 3000) AS i RETURN CASE WHEN i % 3 = 0 THEN toString(i) ELSE i END AS v ORDER BY v LIMIT 3", BOTH, "social"),
    ("L19", "MATCH (n) RETURN n.name AS n2 ORDER BY n.w DESC, n2 LIMIT 4", BOTH, "social"),
    ("L20", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) RETURN a.name AS n, c.name AS c ORDER BY c DESC, n", BOTH, "social"),
]:
    ordered(case_id, query, languages, fixture)

# M: EXISTS and COUNT subqueries: nodes and edges shared with the row, nulls, paths, a
# second pattern and path modes. M41 to M48: two subqueries beside an aggregate or in an ORDER
# BY keep their own values (0.6.5; both had the value of one before)
for case_id, query, languages, fixture in [
    ("M1", "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE EXISTS { MATCH (b)-[:KNOWS]->(a) } RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("M2", "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE NOT EXISTS { MATCH (b)-[:KNOWS]->(a) } RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("M3", "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE EXISTS { MATCH (b)-[:KNOWS]->(a) } OR a.name = 'Jules' RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("M4", "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) WHERE EXISTS { MATCH (c)-[:KNOWS]->(a) } RETURN a.name AS a, b.name AS b, c.name AS c", BOTH, "social"),
    ("M5", "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN a.name AS a, c.name AS c, EXISTS { MATCH (c)-[:KNOWS]->(a) } AS closes, COUNT { MATCH (c)-[:KNOWS]->(a) } AS n", BOTH, "social"),
    ("M6", "MATCH (a)-[r]->(b) WHERE EXISTS { MATCH (x)-[r]->(:City) } RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("M7", "MATCH (a)-[r]->(b) RETURN a.name AS a, b.name AS b, EXISTS { MATCH (x)-[r]->(:City) } AS home, COUNT { MATCH ()-[r]->() } AS one", BOTH, "social"),
    ("M8", "MATCH (c:City) WHERE EXISTS { MATCH (x)-[:WORKS_AT]->() } RETURN c.name AS c", BOTH, "social"),
    ("M9", "MATCH (c:City) WHERE NOT EXISTS { MATCH (x)-[:WORKS_AT]->() } RETURN c.name AS c", BOTH, "social"),
    ("M10", "MATCH (c:City) RETURN c.name AS c, COUNT { MATCH (x)-[:KNOWS]->(y) } AS knows, EXISTS { MATCH (x)-[:LIVES_IN]->(y) } AS lives", BOTH, "social"),
    ("M11", "MATCH (c:City) RETURN c.name AS c, EXISTS { MATCH (p)-[:LIVES_IN]->(c) } AS e, COUNT { MATCH (p)-[:LIVES_IN]->(c) } AS n", BOTH, "social"),
    ("M12", "MATCH (c:City) WHERE EXISTS { MATCH (p)-[:LIVES_IN]->(c) } RETURN c.name AS c", BOTH, "social"),
    ("M13", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) RETURN a.name AS a, EXISTS { MATCH (c)<-[:LIVES_IN]-() } AS e, COUNT { MATCH (c)<-[:LIVES_IN]-() } AS n", BOTH, "social"),
    ("M14", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) WITH a, c WHERE NOT EXISTS { MATCH (c)<-[:LIVES_IN]-() } RETURN a.name AS a", BOTH, "social"),
    ("M15", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) WITH a, c WHERE EXISTS { MATCH (c)<-[:LIVES_IN]-() } RETURN a.name AS a", BOTH, "social"),
    ("M16", "MATCH (a:Person {name: 'Alix'}), (b:Person) RETURN b.name AS b, EXISTS { MATCH (a)-[:KNOWS*1..2]->(b) } AS near", BOTH, "social"),
    ("M17", "MATCH (a:Person {name: 'Alix'}), (b:Person) WHERE EXISTS { MATCH (a)-[:KNOWS*1..2]->(b) } RETURN b.name AS b", BOTH, "social"),
    ("M18", "MATCH (a:Person {name: 'Alix'}), (b:Person) RETURN b.name AS b, EXISTS { MATCH (a)-[:KNOWS*]->(b) } AS reach", BOTH, "social"),
    ("M19", "MATCH (a:Person) WITH a, a AS b RETURN a.name AS a, EXISTS { MATCH (a)-[:KNOWS*1..2]-(b) } AS back, EXISTS { MATCH (a)-[:KNOWS*1..3]->(b) } AS closed", BOTH, "social"),
    ("M20", "MATCH (a:Person {name: 'Alix'})-[rs:KNOWS*1..3]->(b) RETURN b.name AS b, size(rs) AS hops, EXISTS { MATCH (x)<-[rs:KNOWS*]-(y) } AS rev, EXISTS { MATCH (x)-[rs:KNOWS*1..2]->(y) } AS short, EXISTS { MATCH (b)-[rs:KNOWS*]->(y) } AS from_b", BOTH, "social"),
    ("M21", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b), (c:Robot) } RETURN a.name AS a", BOTH, "social"),
    ("M22", "MATCH (a:Person) RETURN a.name AS a, EXISTS { MATCH (a)-[:KNOWS]->(b), (c:Robot) } AS e", BOTH, "social"),
    ("M23", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b) MATCH (b:City) } RETURN a.name AS a", CYPHER, "social"),
    ("M24", "MATCH (a:Person) RETURN a.name AS a, COUNT { MATCH (a)-[r]->(b) MATCH (b:City) } AS cities", CYPHER, "social"),
    ("M25", "MATCH (a:Person) WHERE EXISTS { MATCH ACYCLIC (a)-[:KNOWS*1..3]->(a) } RETURN a.name AS a", GQL, "social"),
    ("M26", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS*1..3]->(a) } RETURN a.name AS a", GQL, "social"),
    ("M27", "MATCH (a:Person) RETURN a.name AS a, EXISTS { MATCH TRAIL (a)-[:KNOWS*1..2]->(x) } AS e", GQL, "social"),
    ("M28", "MATCH (a:Person) RETURN a.name AS a, CASE WHEN EXISTS { MATCH (a)-[:LIVES_IN]->() } THEN 'housed' ELSE 'not' END AS h", BOTH, "social"),
    ("M29", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:LIVES_IN]->(:City) } OR a.age > 35 RETURN a.name AS a", BOTH, "social"),
    ("M30", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:LIVES_IN]->() } AND EXISTS { MATCH (a)-[:KNOWS]->()-[:KNOWS]->() } RETURN a.name AS a", BOTH, "social"),
    ("M31", "MATCH (a:Person), (b:Person) WHERE (a)-[:KNOWS]->(b) RETURN a.name AS a, b.name AS b", CYPHER, "social"),
    ("M32", "MATCH (a:Person), (b:Person) WHERE NOT (a)-[:KNOWS]->(b) AND a <> b RETURN a.name AS a, b.name AS b", CYPHER, "social"),
    ("M33", "MATCH (a:Person), (c:City) WHERE EXISTS { MATCH (a)-[:LIVES_IN]->(c:City) } RETURN a.name AS a, c.name AS c", BOTH, "social"),
    ("M34", "MATCH (a:Person) RETURN a.name AS a, COUNT { MATCH (a)-[:KNOWS]->(f) } AS out, COUNT { MATCH (a)<-[:KNOWS]-(f) } AS inn, COUNT { MATCH (a)-[:KNOWS]-(f) } AS both", BOTH, "social"),
    ("M35", "MATCH (a:Person) WHERE COUNT { MATCH (a)-[:KNOWS]->(f) } = 2 RETURN a.name AS a", BOTH, "social"),
    ("M36", "MATCH (a:Person)-[:KNOWS]->(b) WITH a, b WHERE COUNT { MATCH (b)-[:KNOWS]->(a) } = 0 RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("M37", "MATCH (a:N)-[:NEXT]->(b:N) WHERE EXISTS { MATCH (b)-[:NEXT]->(a) } RETURN count(*) AS n", BOTH, "chain"),
    ("M38", "MATCH (a:N)-[:NEXT]->(b:N) WHERE NOT EXISTS { MATCH (b)-[:NEXT]->(a) } RETURN count(*) AS n", BOTH, "chain"),
    ("M39", "MATCH (n:N) WHERE n.i < 4 RETURN n.i AS i, EXISTS { MATCH (n)-[:NEXT]->(m) } AS out, COUNT { MATCH (m)-[:NEXT]->(n) } AS inn ORDER BY i", BOTH, "chain"),
    ("M40", "MATCH (a:N {i: 10})-[:NEXT]->(b) RETURN b.i AS i, EXISTS { MATCH (a)-[:NEXT]->(b) } AS e, COUNT { MATCH (b)<-[:NEXT]-(a) } AS c", BOTH, "chain"),
    ("M41", "MATCH (a:Person) RETURN COUNT { MATCH (a)-[:KNOWS]->() } AS knows, COUNT { MATCH (a)-[:LIVES_IN]->() } AS homes, count(*) AS n", BOTH, "social"),
    ("M42", "MATCH (a:Person) WITH EXISTS { MATCH (a)<-[:KNOWS]-() } AS known, EXISTS { MATCH (a)-[:LIVES_IN]->() } AS housed, collect(a.name) AS names RETURN known, housed, size(names) AS n", BOTH, "social"),
    ("M43", "MATCH (a:Person) RETURN COUNT { MATCH (a)-[:KNOWS]->() } AS knows, COUNT { MATCH (a)-[:LIVES_IN]->() } AS homes, sum(a.age) + 100 * COUNT { MATCH (a)-[:LIVES_IN]->() } AS x", BOTH, "social"),
    ("M44", "MATCH (a:Person) RETURN COUNT { MATCH (a)-[:KNOWS]->() } AS knows, VALUE { MATCH (a)-[:LIVES_IN]->(c) RETURN count(c) } AS homes, VALUE { MATCH (a)<-[:KNOWS]-(p) RETURN count(p) } AS known, count(*) AS n GROUP BY knows, homes, known", GQL, "social"),
    ("M45", "MATCH (a:Person) RETURN COUNT { MATCH (a)-[:KNOWS]->() } AS knows, COUNT { MATCH (a)-[:LIVES_IN]->() } AS homes, count(*) AS n HAVING COUNT { MATCH (a)-[:LIVES_IN]->() } = 1", GQL, "social"),
    ("M46", "MATCH (a:Person) RETURN DISTINCT a.name AS name, COUNT { MATCH (a)-[:KNOWS]->() } AS knows, COUNT { MATCH (a)-[:LIVES_IN]->() } AS homes ORDER BY COUNT { MATCH (a)-[:LIVES_IN]->() }, name LIMIT 2", BOTH, "social"),
    ("M47", "MATCH (a:Person) RETURN size([(a)-[:KNOWS]->(p) | p]) AS knows, size([(a)-[:LIVES_IN]->(c) | c]) AS homes, count(*) AS n", CYPHER, "social"),
    ("M48", "MATCH (a:Person) RETURN a.age AS age, COUNT { MATCH (a)-[:KNOWS]->() } + count(*) AS x", BOTH, "social"),
    ("M49", "MATCH (a:Person) CALL (a) { MATCH (b:Person) RETURN count(*) AS n HAVING COUNT { MATCH (a)-[:LIVES_IN]->() } > 0 } RETURN a.name AS name, n", GQL, "social"),
    ("M50", "MATCH (a:Person) CALL (a) { MATCH (b:Person) WITH b.age AS age, count(*) AS n WHERE n > COUNT { MATCH (a)-[:KNOWS]->() } RETURN count(*) AS groups } RETURN a.name AS name, groups", BOTH, "social"),
    ("M51", "MATCH (a:Person) RETURN a.age AS age, [x IN [1] | COUNT { MATCH (a)-[:KNOWS]->() }][0] + count(*) AS x", BOTH, "social"),
    ("M52", "MATCH (a:Person)-[:LIVES_IN]->(c) RETURN DISTINCT c.name AS city, VALUE { MATCH (p:Person)-[:LIVES_IN]->(d) RETURN count(*) AS n GROUP BY d.name ORDER BY n DESC LIMIT 1 } AS largest", GQL, "social"),
    ("M53", "RETURN VALUE { MATCH (p:Person) RETURN count(*) AS n LIMIT 0 } AS none, VALUE { MATCH (p:Person) RETURN count(*) AS n LIMIT 1 } AS one", GQL, "social"),
]:
    case(case_id, query, languages, fixture)

# N: nodes and edges through joins, EXISTS, CALL, UNWIND and group keys
for case_id, query in [
    ("N1", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) RETURN a.name AS a, a.w AS w, c.w AS cw"),
    ("N2", "MATCH (a:Person)-[:KNOWS]->(b), (b)-[r:LIVES_IN]->(c) RETURN a.name AS a, b.name AS b, b.w AS bw, r.w AS rw"),
    ("N3", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(m)-[:LIVES_IN]->() } RETURN a.name AS a, a.w AS w"),
    ("N4", "MATCH (a:Person) WHERE NOT EXISTS { MATCH (a)-[:KNOWS]->()-[:KNOWS]->() } RETURN a.name AS a, a.w AS w"),
    ("N5", "MATCH (a:Person) CALL { WITH a RETURN 1 AS one } RETURN a.name AS a, a.w AS w"),
    ("N6", "MATCH ()-[r:KNOWS]->() CALL { RETURN 1 AS one } RETURN r.w AS w"),
    ("N7", "MATCH (a:Person) CALL { WITH a MATCH (a)-[r:KNOWS]->(b) RETURN r, b } RETURN a.name AS a, r.w AS rw, b.w AS bw"),
    ("N8", "MATCH (a:Person) UNWIND [1, 2] AS k RETURN a.name AS a, a.w AS w, k"),
    ("N9", "MATCH (a:Person)-[r]->() WITH a, count(r) AS n RETURN a.name AS a, a.w AS w, n"),
    ("N10", "MATCH ()-[r:KNOWS]->() WITH r, count(*) AS n RETURN r.w AS w, n"),
    ("N11", "MATCH (c:City) OPTIONAL MATCH (p:Person)-[:LIVES_IN]->(c) RETURN c.name AS c, c.w AS w, p.name AS p"),
    # An edge from one part of a subquery and a node from the other stay what they are (0.6.0 read the node as an edge)
    ("N12", "MATCH (a:Person {name: 'Alix'}) CALL { WITH a MATCH (a)-[r:KNOWS]->() RETURN r AS x UNION ALL WITH a MATCH (a)-[:KNOWS]->(b) RETURN b AS x } RETURN x.w AS w"),
]:
    case(case_id, query)

# O: lists of nodes and edges (collect, path functions) and UNWIND of lists computed per row
for case_id, query in [
    ("O1", "MATCH (a:Person) WITH collect(a) AS people UNWIND people AS p RETURN p.name AS n, p.w AS w"),
    ("O2", "MATCH ()-[r:KNOWS]->() WITH collect(r) AS rs UNWIND rs AS e RETURN e.w AS w"),
    ("O3", "MATCH ()-[r:LIVES_IN]->() WITH collect(r) AS rs UNWIND rs AS e RETURN type(e) AS t, e.w AS w"),
    ("O4", "MATCH ()-[r:KNOWS]->() WITH collect(r) AS rs RETURN size([x IN rs WHERE x.w < 10]) AS n"),
    ("O5", "MATCH p = (:Person {name: 'Alix'})-[:KNOWS*2]->() UNWIND relationships(p) AS e RETURN e.w AS w"),
    ("O6", "MATCH p = (:Person {name: 'Jules'})-[:KNOWS]->() UNWIND nodes(p) AS n RETURN n.name AS n, n.w AS w"),
    ("O7", "MATCH (a:Person) UNWIND range(1, a.w - 99) AS i RETURN a.name AS a, i"),
    ("O8", "MATCH ()-[r:LIVES_IN {w: 6}]->() RETURN collect(r) AS rs"),
    ("O9", "MATCH (a:Person)-[r:KNOWS]->() WITH a, count(r) AS n RETURN a, n"),
    ("O10", "MATCH ()-[r:LIVES_IN]->() WITH collect(r) AS rs UNWIND rs AS e MATCH (x)-[e]->(y) RETURN x.name AS x, y.name AS y"),
    ("O11", "MATCH ()-[r:KNOWS {w: 5}]->() WITH collect(r) AS rs RETURN rs[0].w AS w, rs[-1].since AS since"),
    # An UNWIND after WITH ... WHERE unwinds the rows the filter kept (0.5.44 read the first rows of the chunk)
    ("O12", "MATCH (a:Person) WITH a.name AS n, a.age AS age, [a.age, a.age + 1] AS l WHERE age >= 30 UNWIND l AS v RETURN n, v"),
    # A group list of edges keeps its edges through a second variable-length pattern (0.6.3 read their properties as null)
    ("O13", "MATCH (:Person {name: 'Alix'})-[x:KNOWS*0..1]->(m)-[y:KNOWS*1..2]->(c) RETURN m.name AS m, [e IN x | e.w] AS xs, [e IN y | e.w] AS ys, c.name AS c"),
]:
    case(case_id, query)

# P: keys() of nodes and edges, and a variable that is a node, an edge or a value
for case_id, query, languages in [
    ("P1", "MATCH ()-[r:KNOWS {w: 1}]->() RETURN size(keys(r)) AS n, 'since' IN keys(r) AS s", BOTH),
    ("P2", "MATCH ()-[r]->() WHERE 'since' IN keys(r) RETURN count(*) AS n", BOTH),
    ("P3", "MATCH (r) MATCH ()-[r]->() RETURN count(*) AS c", BOTH),
    ("P4", "MATCH (a)-[a]->(b) RETURN count(*) AS c", BOTH),
    ("P5", "MATCH (a)-[r]->(r) RETURN count(*) AS c", BOTH),
    ("P6", "WITH 1 AS r MATCH ()-[r]->() RETURN count(*) AS c", CYPHER),
    ("P7", "MATCH (a:Person) CALL { WITH a MATCH ()-[a]->(b) RETURN b } RETURN count(*) AS c", BOTH),
    ("P8", "MATCH ()-[r:KNOWS]->() CALL { WITH r MATCH (x)-[r]->(y) RETURN x.name AS xn } RETURN count(*) AS c", BOTH),
]:
    case(case_id, query, languages)

# Q: EXISTS and COUNT subqueries tied to the outer row by a value, or that one edge does not decide
for case_id, query in [
    ("Q1", "MATCH (a:Person) RETURN a.name AS n, EXISTS { MATCH (c:City) WHERE c.w = a.w + 4 } AS e"),
    ("Q2", "MATCH (a:Person) RETURN a.name AS n, COUNT { MATCH (b:Person) WHERE b.age < a.age } AS younger"),
    ("Q3", "MATCH (a:Person) WHERE COUNT { MATCH (b:Person) WHERE b.age < a.age } = 2 RETURN a.name AS n"),
    ("Q4", "UNWIND [25, 30] AS k RETURN k, COUNT { MATCH (p:Person {age: k}) } AS c"),
    ("Q5", "MATCH (a:Person) RETURN a.name AS n, COUNT { MATCH (a)-[:KNOWS*1..2]->() } AS c"),
    ("Q6", "MATCH (a:Person) WHERE COUNT { MATCH (a)-[:KNOWS]->(b), (c:Robot) } = 0 RETURN a.name AS n"),
    ("Q7", "MATCH (a:Person)-[:KNOWS]->(b) WITH a WHERE COUNT { MATCH (a)-[:KNOWS]->(x), (y:City) } = 6 RETURN a.name AS n"),
    ("Q8", "MATCH (a:Person) WITH a, COUNT { MATCH (b:Person) WHERE b.age < a.age } AS y RETURN a.name AS n, y"),
]:
    case(case_id, query)

# R: EXISTS in WHERE tied to the outer row by a value, inside OR, and through the row's edge;
#    R6: a CALL subquery over two edges in a row, which runs again for each outer row like those
for case_id, query in [
    ("R1", "MATCH (a:Person) WHERE EXISTS { MATCH (c:City) WHERE c.w = a.w + 4 } RETURN a.name AS n"),
    ("R2", "MATCH (a:Person) WHERE NOT EXISTS { MATCH (c:City) WHERE c.w = a.w + 4 } RETURN a.name AS n"),
    ("R3", "MATCH (a:Person)-[:KNOWS]->(b) WITH a WHERE a.name = 'Jules' OR EXISTS { MATCH (a)-[:KNOWS]->(x), (c:City) WHERE c.w = a.w + 4 } RETURN a.name AS n"),
    ("R4", "MATCH (a:Person)-[r:KNOWS]->(b) WHERE EXISTS { MATCH (a)-[s:KNOWS]->(c) WHERE s <> r } RETURN a.name AS a, b.name AS b"),
    ("R5", "UNWIND [25, 31] AS k WITH k WHERE EXISTS { MATCH (p:Person {age: k}) } RETURN k"),
]:
    case(case_id, query)
case("R6", "MATCH (a:Person) CALL { WITH a MATCH (a)-[:KNOWS]->(m)-[:KNOWS]->(x) RETURN x.name AS x } RETURN a.name AS a, x", CYPHER)

# S: GQL VALUE subqueries returning count(x) skip nulls and count DISTINCT values once
for case_id, query in [
    ("S1", "MATCH (a:Person) RETURN a.name AS n, VALUE { MATCH (a)-[:KNOWS]->(b) RETURN count(b.w) } AS c"),
    ("S2", "MATCH (a:Person) RETURN a.name AS n, VALUE { MATCH (a)-[:KNOWS]->(b), (c:City) RETURN count(DISTINCT b) } AS c"),
    ("S3", "MATCH (a:Person) WHERE VALUE { MATCH (a)-[:KNOWS]->(b) RETURN count(b.w) } = 1 RETURN a.name AS n"),
]:
    case(case_id, query, GQL)

# T: the MATCH clauses of a subquery go on from each other
for case_id, query, languages in [
    ("T1", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b) MATCH (b)-[:LIVES_IN]->(c:City) } RETURN a.name AS n", BOTH),
    ("T2", "MATCH (a:Person) RETURN a.name AS n, COUNT { MATCH (a)-[:KNOWS]->(b) MATCH (b:City) } AS c", BOTH),
    ("T3", "MATCH (a:Person) RETURN a.name AS n, COUNT { MATCH (a)-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:LIVES_IN]->(c) } AS c", GQL),
]:
    case(case_id, query, languages)

# U: a Cypher importing WITH only lists outer variables, as in Neo4j
for case_id, query in [
    ("U1", "MATCH (a:Person) CALL { WITH a WHERE a.age > 30 RETURN a.name AS m } RETURN m"),
    ("U2", "MATCH (a:Person) CALL { WITH a AS b RETURN b.name AS m } RETURN m"),
    ("U3", "MATCH (a:Person) CALL { WITH a WITH a WHERE a.age > 30 RETURN a.name AS m } RETURN m"),
    ("U4", "MATCH (a:Person) CALL { WITH a WITH a AS b RETURN b.name AS m } RETURN a.name AS a, m"),
]:
    case(case_id, query, CYPHER)

# V: the nodes and edges a CALL subquery returns are the nodes and edges themselves
V_NODE = "MATCH (a:Person {name: 'Alix'}) CALL { WITH a MATCH (a)-[:KNOWS]->(b) RETURN b }"
V_EDGE = "MATCH (a:Person {name: 'Alix'}) CALL { WITH a MATCH (a)-[r:KNOWS]->() RETURN r }"
for case_id, query in [
    ("V1", f"{V_NODE} MATCH (b)-[:KNOWS]->(y) RETURN b.name AS b, y.name AS y"),
    ("V2", f"{V_NODE} MATCH (x:Person)-[:KNOWS]->(b) RETURN b.name AS b, x.name AS x"),
    ("V3", f"{V_NODE} MATCH (y:Person) WHERE y = b RETURN y.name AS y"),
    ("V4", "MATCH (a:Person {name: 'Alix'}) CALL { WITH a MATCH (a)-[:KNOWS]->(b) RETURN b, id(b) AS inner } RETURN b.name AS b, id(b) = inner AS same"),
    ("V5", f"{V_EDGE} RETURN type(r) AS t, r.w AS w"),
    ("V6", f"{V_EDGE} MATCH (x)-[r]->(z) RETURN x.name AS x, z.name AS z"),
    ("V7", "CALL { MATCH (c:City) RETURN c } MATCH (p:Person)-[:LIVES_IN]->(c) RETURN p.name AS p, c.name AS c"),
]:
    case(case_id, query)
case("V8", V_NODE, CYPHER)

# W: a GQL CALL subquery sees the outer row's variables, or those its scope clause names
for case_id, query in [
    ("W1", "MATCH (a:Person {name: 'Alix'}) CALL { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS bn } RETURN bn"),
    ("W2", "MATCH ()-[r:KNOWS]->() CALL { MATCH (x)-[r]->(y) RETURN x.name AS xn } RETURN count(*) AS c"),
    ("W3", "MATCH (a:Person) CALL { WITH a WHERE a.age > 30 RETURN a.name AS m } RETURN m"),
    ("W4", "MATCH (a:Person {name: 'Alix'}) CALL (a) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS bn } RETURN bn"),
    ("W5", "MATCH (a:Person {name: 'Alix'}) CALL () { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS bn } RETURN count(*) AS c"),
    ("W6", "MATCH (a:Person {name: 'Alix'}), (c:City {name: 'Paris'}) CALL (a) { MATCH (c:City) RETURN count(c) AS n } RETURN n"),
    ("W7", "MATCH (a:Person) OPTIONAL CALL (a) { MATCH (a)-[:LIVES_IN]->(c) RETURN c.name AS c } RETURN a.name AS a, c"),
]:
    case(case_id, query, GQL)

# X: a Cypher CALL subquery with a variable scope clause
for case_id, query in [
    ("X1", "MATCH (a:Person {name: 'Alix'}) CALL (a) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS bn } RETURN bn"),
    ("X2", "MATCH (a:Person {name: 'Alix'}) CALL (*) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS bn } RETURN bn"),
    ("X3", "MATCH (a:Person {name: 'Alix'}) CALL () { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS bn } RETURN count(*) AS c"),
    ("X4", "MATCH (a:Person {name: 'Alix'}), (c:City {name: 'Paris'}) CALL (a) { MATCH (c:City) RETURN count(c) AS n } RETURN n"),
    ("X5", "MATCH (a:Person) CALL (a) { WITH a WHERE a.age > 30 RETURN a.name AS m } RETURN m"),
]:
    case(case_id, query, CYPHER)

# Y: RETURN * in a CALL subquery returns the variables the subquery binds itself
Y_STAR = "MATCH (a:Person {name: 'Alix'}) CALL { WITH a MATCH (a)-[:KNOWS]->(b) RETURN * }"
for case_id, query, languages in [
    ("Y1", f"{Y_STAR} RETURN a.name AS a, b.name AS b", BOTH),
    ("Y2", f"{Y_STAR} MATCH (x:Person)-[:KNOWS]->(b) RETURN b.name AS b, x.name AS x", BOTH),
    ("Y3", "CALL { MATCH (c:City) RETURN * } RETURN c.name AS c", BOTH),
    ("Y4", "MATCH (a:Person {name: 'Alix'}) CALL { MATCH (a)-[r:KNOWS]->(b) RETURN * } RETURN type(r) AS t, b.name AS b", GQL),
]:
    case(case_id, query, languages)

# Z: a CALL subquery's RETURN under ORDER BY and LIMIT passes on its nodes too
for case_id, query in [
    ("Z1", "MATCH (a:Person {name: 'Alix'}) CALL { MATCH (a)-[:KNOWS]->(b) RETURN b ORDER BY b.name DESC LIMIT 1 } MATCH (b)-[:KNOWS]->(y) RETURN b.name AS b, y.name AS y"),
    ("Z2", "MATCH (a:Person {name: 'Alix'}) CALL { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS n ORDER BY b.age LIMIT 1 } RETURN n"),
]:
    case(case_id, query, GQL)

# AA: one-hop quantifiers bind a list, collected list items stay edges, pattern comprehensions in aggregates
for case_id, query, languages in [
    ("AA1", "MATCH (a:Person {name: 'Alix'})-[rs:KNOWS*1..1]->(b) RETURN b.name AS b, size(rs) AS n", CYPHER),
    ("AA2", "MATCH (a:Person {name: 'Alix'})-[rs:KNOWS]->{1,1}(b) RETURN b.name AS b, size(rs) AS n", GQL),
    ("AA3", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS]->(b) WITH collect(last(relationships(p))) AS es UNWIND es AS e RETURN e.w AS w", BOTH),
    ("AA4", "MATCH (a:Person) RETURN sum(size([(a)-[:KNOWS]->(b) | b])) AS n", CYPHER),
    ("AA5", "MATCH (a:Person) RETURN a.name AS a, size([(a)-[:KNOWS]->(b) | b]) AS n", CYPHER),
    ("AA6", "MATCH (a:Person) RETURN a.name AS a, size(a{.name, knows: [(a)-[:KNOWS]->(b) | b]}.knows) AS n", CYPHER),
    # A pattern comprehension in a WHERE runs (0.6.4); in 0.6.3 it was an internal error
    ("AA7", "MATCH (a:Person) WHERE size([(a)-[:KNOWS]->(b) | b]) > 1 RETURN a.name AS a", CYPHER),
    ("AA8", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) WHERE size([(c)<-[:LIVES_IN]-(p) | p]) = 1 RETURN a.name AS a, c.name AS c", CYPHER),
]:
    case(case_id, query, languages)

# AB: a CALL subquery returns new names only; a WITH ends the scope of what it leaves out
for case_id, query in [
    ("AB1", "MATCH (a:Person {name: 'Alix'}) CALL { RETURN 1 AS a } RETURN a"),
    ("AB2", "MATCH (a:Person {name: 'Alix'}) CALL (a) { RETURN a } RETURN a.name AS n"),
    ("AB3", "MATCH (a:Person {name: 'Alix'}) WITH 1 AS x RETURN a.name AS n"),
    ("AB4", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) WITH a, count(b) AS k RETURN a.name AS n, k } RETURN n, k"),
    ("AB5", "MATCH (a:Person {name: 'Alix'}) WITH a.name RETURN a.name"),
]:
    case(case_id, query, BOTH)

# AC: subquery bodies: ORDER BY, SKIP, LIMIT and UNION in CALL; OPTIONAL MATCH in and before subqueries
for case_id, query, languages in [
    ("AC1", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS f ORDER BY b.age DESC LIMIT 1 } RETURN a.name AS a, f", BOTH),
    ("AC2", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS f ORDER BY f SKIP 1 } RETURN a.name AS a, f", BOTH),
    ("AC3", "MATCH (a:Person {name: 'Alix'}) CALL (a) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS x UNION MATCH (b)-[:KNOWS]->(a) RETURN b.name AS x } RETURN x", BOTH),
    ("AC4", "MATCH (a:Person {name: 'Alix'}) CALL (a) { RETURN a.name AS x UNION ALL RETURN a.name AS x } RETURN x", BOTH),
    ("AC5", "MATCH (a:Person) CALL { WITH a ORDER BY a.age MATCH (a)-[:KNOWS]->(b) RETURN b.name AS f } RETURN f", CYPHER),
    ("AC6", "RETURN 1 AS x UNION ALL RETURN 1 AS x UNION RETURN 1 AS x", CYPHER),
    ("AC7", "MATCH (a:Person) RETURN a.name AS a, COUNT { MATCH (a)-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:LIVES_IN]->(c) } AS n", BOTH),
    ("AC8", "OPTIONAL MATCH (x:Robot) RETURN x.name AS x", BOTH),
    ("AC9", "MATCH (p:Person) RETURN p.name AS p, VALUE { OPTIONAL MATCH (p)-[:KNOWS]->(f) RETURN count(f) } AS friends", GQL),
    ("AC10", "MATCH (p:Person) RETURN p.name AS p, COUNT { OPTIONAL MATCH (p)-[:KNOWS]->(f) } AS n", BOTH),
    ("AC11", "MATCH (p:Person) WHERE EXISTS { OPTIONAL MATCH (p)-[:LIVES_IN]->(c) } RETURN p.name AS p", BOTH),
    ("AC12", "MATCH (a:Person {name: 'Alix'})-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:KNOWS]->(c) WHERE c.age > a.age RETURN b.name AS b, c.name AS c", BOTH),
    ("AC13", "MATCH (a:Person {name: 'Alix'})-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:KNOWS]->(c WHERE c.age > a.age) RETURN b.name AS b, c.name AS c", GQL),
]:
    case(case_id, query, languages)

# AD: a subquery that imports nothing sees no outer variable
for case_id, query, languages in [
    ("AD1", "MATCH (a:Person) CALL () { MATCH (b:Person) WHERE b.age > a.age RETURN count(b) AS c } RETURN a.name AS a, c", BOTH),
    ("AD2", "MATCH (a:Person) CALL { MATCH (b:Person) WHERE b.age > a.age RETURN count(b) AS c } RETURN a.name AS a, c", CYPHER),
    ("AD3", "UNWIND [1] AS a CALL () { MATCH (a) RETURN a AS x } RETURN count(x) AS n", BOTH),
]:
    case(case_id, query, languages)

# AE: a later pattern back to a variable bound before a shortest path, and subqueries that share nothing
for case_id, query, languages in [
    ("AE1", "MATCH p = shortestPath((a:Person {name: 'Gus'})-[:KNOWS*]->(b:Person {name: 'Alix'})) MATCH (b)-[:KNOWS]->(c)-[:KNOWS]->(a) RETURN c.name AS c", CYPHER),
    ("AE2", "MATCH p = ANY SHORTEST (a:Person {name: 'Gus'})-[:KNOWS]->+(b:Person {name: 'Alix'}) MATCH (b)-[:KNOWS]->(c)-[:KNOWS]->(a) RETURN c.name AS c", GQL),
    ("AE3", "MATCH (c:City) RETURN c.name AS c, COUNT { MATCH (x)-[:KNOWS]->(y) } AS n", BOTH),
    ("AE4", "MATCH (c:City) RETURN c.name AS c, EXISTS { MATCH (x)-[:LIVES_IN]->(y:City {name: 'Paris'}) } AS e", BOTH),
]:
    case(case_id, query, languages)

# AF: GQL NEXT passes rows on; a VALUE subquery reads the outer row (read only: the fixtures are shared)
for case_id, query in [
    ("AF1", "MATCH (a:Person {name: 'Alix'}) RETURN a NEXT MATCH (a)-[:KNOWS]->(b) RETURN b.name AS b"),
    ("AF2", "MATCH (a:Person {name: 'Alix'}) RETURN a.age AS x NEXT RETURN x + 1 AS y"),
    ("AF3", "MATCH (p:Person) RETURN p.name AS p, VALUE { MATCH (p)-[:KNOWS]->(f) RETURN f.name ORDER BY f.name LIMIT 1 } AS first"),
    ("AF4", "MATCH (p:Person) WHERE VALUE { MATCH (p)-[:KNOWS]->(f) RETURN f.name ORDER BY f.name LIMIT 1 } IS NOT NULL RETURN p.name AS p"),
]:
    case(case_id, query, GQL)

# AG: node patterns with several labels (the label with the fewest nodes is scanned) and
#     lookups of a labeled node by an indexed property, on skewed labels; AG101 to AG123
#     are AG1 to AG23 with an index on `id`. AG21 to AG23: a label under NOT or OR is
#     no requirement of the node, so the scan keeps the pattern's label. AG24 to AG29: a
#     label in WHERE on a node without one in the pattern (#457), scanned as that label
#     unless NOT or an OR with another condition makes it no requirement. AG30 to AG34:
#     an OR of labels reads the nodes of those labels, each once (t0 has both)
for fixture, offset in [("labels", 0), ("labels_indexed", 100)]:
    for number, query, is_ordered in [
        (1, "MATCH (n:Graph:Repository) RETURN n.id AS id", False),
        (2, "MATCH (n:Repository:Graph) RETURN n.id AS id", False),
        (3, "MATCH (n:Repository:Graph) RETURN n.id AS id ORDER BY id DESC", True),
        (4, "MATCH (n:Graph:Repository) RETURN count(n) AS c", False),
        (5, "MATCH (n:Graph:Repository {id: 'r1'}) RETURN n.id AS id", False),
        (6, "MATCH (n:Repository:Graph {id: 'r1'}) RETURN n.id AS id", False),
        (7, "MATCH (n:Graph:Repository {id: 'g3'}) RETURN n.id AS id", False),
        (8, "MATCH (n:Repository:Graph {id: 'p3'}) RETURN n.id AS id", False),
        (9, "MATCH (n:Graph {id: 'r2'}) RETURN n.id AS id", False),
        (10, "MATCH (n:Graph {id: 'p3'}) RETURN n.id AS id", False),
        (11, "MATCH (n:Graph) WHERE n.id IN ['g19', 'r0', 'p3', 'missing', 'r2'] RETURN n.id AS id", False),
        (12, "MATCH (n:Repository:Graph) WHERE n.id IN ['g19', 'r0', 'p3', 'missing', 'r2'] RETURN n.id AS id", False),
        (13, "MATCH (n:Graph:Repository {n: 2}) RETURN n.id AS id", False),
        (14, "MATCH (n:Graph:Repository) WHERE n.n > 0 RETURN n.id AS id", False),
        (15, "MATCH (n:Graph) WHERE n:Repository RETURN n.id AS id", False),
        (16, "MATCH (n:Repository:Graph)-[r:HAS]->(m) RETURN n.id AS n, r.w AS w, m.id AS m", False),
        (17, "MATCH (a:Graph {id: 'g88'}) MATCH (n:Graph:Repository) RETURN a.id AS a, n.id AS n", False),
        (18, "MATCH (a:Graph {id: 'g88'}) OPTIONAL MATCH (n:Graph:Repository {id: 'p1'}) RETURN a.id AS a, n.id AS n", False),
        (19, "MATCH (n:Tag:Topic) RETURN n.id AS id", False),
        (20, "MATCH (n:Topic:Tag) RETURN n.id AS id", False),
        (21, "MATCH (n:Graph) WHERE NOT n:Repository RETURN count(n) AS c", False),
        (22, "MATCH (n:Graph) WHERE n:Repository OR n.n = 5 RETURN count(n) AS c", False),
        (23, "MATCH (n:Graph) WHERE NOT (n:Repository AND n.n = 1) RETURN count(n) AS c", False),
        (24, "MATCH (n) WHERE n:Repository RETURN n.id AS id", False),
        (25, "MATCH (n) WHERE 'Repository' IN labels(n) RETURN n.id AS id", False),
        (26, "MATCH (n) WHERE n:Repository AND n.n < 2 RETURN n.id AS id", False),
        (27, "MATCH (n) WHERE n:Graph AND n:Repository RETURN n.id AS id", False),
        (28, "MATCH (n) WHERE NOT n:Graph RETURN count(n) AS c", False),
        (29, "MATCH (n) WHERE n:Repository OR n.id = 't1' RETURN count(n) AS c", False),
        (30, "MATCH (n) WHERE n:Tag OR n:Topic RETURN n.id AS id", False),
        (31, "MATCH (n) WHERE 'Tag' IN labels(n) OR 'Topic' IN labels(n) RETURN n.id AS id", False),
        (32, "MATCH (n) WHERE any(l IN labels(n) WHERE l IN ['Topic', 'Tag']) RETURN n.id AS id", False),
        (33, "MATCH (n) WHERE (n:Tag OR n:Topic) AND n.id <> 't1' RETURN n.id AS id", False),
        (34, "MATCH (n) WHERE n:Graph OR n:Repository RETURN count(n) AS c", False),
    ]:
        case(f"AG{offset + number}", query, BOTH, fixture, is_ordered)

# AH: a WHERE conjunct moves only where every variable it reads is bound (#455): a later
#     MATCH's scan, one side of a join, the input of a CALL subquery; a filter on
#     length(p) stays above the expand that binds p. AH9 and AH10 are the shape of #455.
#     AH14 to AH16: a filter on a variable a WITH drops or renames is not copied onto the
#     OPTIONAL MATCH variable of that name. AH17 to AH19: a condition without variables
#     filters the one row a query starts from.
#     AH111 to AH113: a key from the row looked up through the checks of the other labels
#     (AH211 to AH213: the same with an index on `id`)
for case_id, query, languages in [
    ("AH1", "MATCH p = (a:Person)-[:KNOWS]->(b) WHERE length(p) >= 1 RETURN a.name AS a, b.name AS b", BOTH),
    ("AH2", "MATCH p = (a:Person)-[:KNOWS*1..2]->(b) WHERE length(p) = 2 RETURN a.name AS a, b.name AS b", BOTH),
    ("AH3", "MATCH (x:City), (a:Person), p = (a)-[:KNOWS]->(b) WHERE length(p) * 104 >= x.w RETURN x.name AS x, a.name AS a, b.name AS b", BOTH),
    ("AH4", "UNWIND ['Paris'] AS u MATCH (x:City), (a:Person), (a)-[:LIVES_IN]->(c) WHERE c.name = u RETURN x.name AS x, a.name AS a", BOTH),
    ("AH5", "MATCH (a:Person) CALL { WITH a RETURN a.age AS g } WITH * WHERE a.age = g RETURN a.name AS a, g", CYPHER),
    ("AH6", "MATCH (a:Person) MATCH (c:City) CALL { WITH c RETURN c.w AS w } WITH * WHERE a.w + 4 = w RETURN a.name AS a, c.name AS c", CYPHER),
    ("AH7", "MATCH (a:Person) CALL { MATCH (x:City), (y:City) RETURN x, y } WITH * WHERE a.w + 4 = x.w RETURN a.name AS a, x.name AS x, y.name AS y", CYPHER),
    ("AH8", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c), (x:City) WITH * WHERE c.w = a.w + 4 RETURN a.name AS a, c.name AS c, x.name AS x", CYPHER),
    ("AH9", "MATCH (a:Person)-[:KNOWS]->(b) WHERE a.age > 25 MATCH (x:City), (y:City) WHERE x.w = a.w + 4 AND y.w = b.w + 4 RETURN a.name AS a, b.name AS b, x.name AS x, y.name AS y", CYPHER),
    ("AH10", "MATCH (a:Person)-[:KNOWS]->(b) MATCH (x:City), (y:City) WHERE a.age > 25 AND x.w = a.w + 4 AND y.w = b.w + 4 RETURN a.name AS a, b.name AS b, x.name AS x, y.name AS y", BOTH),
    ("AH14", "MATCH (a:Person) WHERE a.age = 30 WITH a AS x OPTIONAL MATCH (a:City)<-[:LIVES_IN]-(y) RETURN x.name AS x, a.name AS a, y.name AS y", CYPHER),
    ("AH15", "MATCH (a:Person), (c:City) WHERE a.age = 30 WITH c AS a OPTIONAL MATCH (a)<-[:LIVES_IN]-(y) RETURN a.name AS a, y.name AS y", CYPHER),
    ("AH16", "MATCH (a:Person) MATCH (b:Person) WHERE a.age = 30 WITH b OPTIONAL MATCH (a:City)<-[:LIVES_IN]-(y) RETURN b.name AS b, a.name AS a, y.name AS y", BOTH),
    ("AH17", "WITH 1 AS x WHERE 1 = 1 RETURN x", CYPHER),
    ("AH18", "CALL { RETURN 1 AS x } WITH * WHERE 1 = 1 RETURN x", BOTH),
    ("AH19", "OPTIONAL MATCH (a:Person) WITH * WHERE 1 = 1 RETURN a.name AS a", BOTH),
]:
    case(case_id, query, languages)
for fixture, offset in [("labels", 100), ("labels_indexed", 200)]:
    for number, query in [
        (11, "UNWIND ['r0', 'g3', 'p1', 'r2'] AS k MATCH (n:Graph:Repository {id: k}) RETURN k, n.n AS n"),
        (12, "UNWIND ['r0', 'g3', 'p1', 'r2'] AS k MATCH (n:Repository:Graph {id: k}) RETURN k, n.n AS n"),
        (13, "MATCH (a:Repository {id: 'r1'}) CALL (a) { MATCH (n:Graph:Repository {id: a.id}) RETURN n.n AS n } RETURN a.id AS a, n"),
    ]:
        case(f"AH{offset + number}", query, GQL if number == 13 else BOTH, fixture)

# AI: the distinct nodes (#463) a variable-length pattern reaches (DISTINCT, count(DISTINCT), min,
#     max): each node once per source instead of once per walk, round the KNOWS triangle,
#     back along the first edge and across edge types; once over all sources when only the
#     end nodes are read (AI9 and AI11), once per source when the source is read (AI10)
for case_id, query in [
    ("AI1", "MATCH (a:Person {name: 'Alix'})-[*1..2]-(b) RETURN DISTINCT b.name AS b"),
    ("AI2", "MATCH (a:Person {name: 'Alix'})-[:KNOWS*2..3]-(b) RETURN DISTINCT b.name AS b"),
    ("AI3", "MATCH (a:Person)-[:KNOWS*0..2]->(b) RETURN DISTINCT b.name AS b"),
    ("AI4", "MATCH (a:Person)-[:KNOWS*1..3]-(b) RETURN a.name AS a, count(DISTINCT b) AS n"),
    ("AI5", "MATCH (a:Person)-[*1..2]->(b) WHERE b.age > 26 RETURN min(b.age) AS lo, max(b.age) AS hi"),
    ("AI6", "MATCH (a:Person {name: 'Gus'})<-[:KNOWS*1..3]-(b) RETURN DISTINCT b.name AS b"),
    ("AI7", "MATCH (a:Person)-[*1..2]-(c:City) RETURN DISTINCT c.name AS c"),
    ("AI8", "MATCH (a:Person {name: 'Jules'})-[*1..3]-(b) WITH DISTINCT b RETURN b.name AS name, b.w AS w"),
    ("AI9", "MATCH (a:Person)-[:KNOWS*2..3]->(b) RETURN DISTINCT b.name AS b"),
    ("AI10", "MATCH (a:Person)-[:KNOWS*1..3]-(b) RETURN DISTINCT a.name AS a, b.name AS b"),
    ("AI11", "MATCH (a:Person)-[*1..2]-(b) WITH b.name AS name RETURN DISTINCT name"),
]:
    case(case_id, query)

# AJ: a later MATCH joined to an earlier one by equal values runs as a hash join (#455):
#     keys of both kinds of number, numeric strings and NULL (AJ3), more keys, keys
#     computed from properties, conjuncts beside the keys, the checks of more labels
#     (AJ8), and more rows than a batch holds (AJ9)
for case_id, query, languages, fixture in [
    ("AJ1", "MATCH (a:Person) MATCH (c:City) WHERE c.w = a.w + 4 RETURN a.name AS a, c.name AS c", BOTH, "social"),
    ("AJ2", "MATCH (a:Person) MATCH (b:Person) WHERE b.age = a.age RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("AJ3", "UNWIND [{k: 100}, {k: '100'}, {k: 100.0}, {k: '100.0'}, {k: null}, {k: 1e-17}] AS r MATCH (p:Person) WHERE p.w = r.k RETURN r.k AS k, p.name AS p", BOTH, "social"),
    ("AJ4", "MATCH (a:Person) MATCH (b:Person) WHERE b.age = a.age AND b.w = a.w RETURN a.name AS a, b.name AS b", BOTH, "social"),
    ("AJ5", "MATCH (a:Person)-[:LIVES_IN]->(c) MATCH (d:City) WHERE toUpper(d.name) = toUpper(c.name) AND d.w > 100 RETURN a.name AS a, d.name AS d", BOTH, "social"),
    ("AJ6", "MATCH (a:N) MATCH (b:N) WHERE a.i < 50 AND b.m = a.i % 7 AND b.i < 100 RETURN count(*) AS c, sum(b.i) AS s", BOTH, "chain"),
    ("AJ7", "MATCH (a:N) MATCH (b:N) WHERE a.i < 30 AND toString(b.i) = toString(a.m) RETURN a.i AS a, b.i AS b", BOTH, "chain"),
    ("AJ8", "MATCH (r:Repository) MATCH (n:Graph:Repository) WHERE r.n < 3 AND n.n = r.n RETURN r.id AS r, n.id AS n", BOTH, "labels"),
]:
    case(case_id, query, languages, fixture)
ordered("AJ9", "MATCH (a:N) MATCH (b:N) WHERE a.i < 3000 AND b.i = a.i * 2 RETURN a.i AS a, b.i AS b ORDER BY a DESC LIMIT 5", BOTH, "chain")

# AK: a compacted database reads each label of a node with several: labels(n), scans
#     and counts of each label, patterns with several labels, and a traversal from them
for case_id, query in [
    ("AK1", "MATCH (n {id: 'r1'}) RETURN labels(n) AS l"),
    ("AK2", "MATCH (n:Repository) RETURN n.id AS id"),
    ("AK3", "MATCH (n:Graph) RETURN count(n) AS c"),
    ("AK4", "MATCH (n:Graph:Repository) RETURN n.id AS id"),
    ("AK5", "MATCH (n:Repository:Graph)-[r:HAS]->(m) RETURN n.id AS n, r.w AS w, m.id AS m"),
    ("AK6", "MATCH (n:Tag) RETURN n.id AS id"),
    ("AK7", "MATCH (n:Topic:Tag) RETURN n.id AS id"),
    ("AK8", "MATCH (n:Graph) WHERE NOT n:Repository RETURN count(n) AS c"),
    ("AK9", "MATCH (n:Repository) WHERE n.n = 2 RETURN n.id AS id, n.w AS w"),
]:
    case(case_id, query, BOTH, "labels_compacted")

# AM: a part of a later MATCH that reuses a node or edge an earlier clause bound goes on
#     from it, whatever the order of the parts (AM3: the order that already worked), with a
#     WHERE after either MATCH (AM5 in Cypher, AM10 its GQL form inside the pattern), in an
#     OPTIONAL MATCH, in a CALL subquery (AM11: WITH *), with a third part joined on a
#     variable of the second (AM9), and a part that reads an unwound value (AM12)
for case_id, query, languages in [
    ("AM1", "MATCH (a:Person) MATCH (c:City), (a)-[:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c", BOTH),
    ("AM2", "MATCH (a:Person) MATCH (c:City), (c)<-[:LIVES_IN]-(a) RETURN a.name AS a, c.name AS c", BOTH),
    ("AM3", "MATCH (a:Person) MATCH (a)-[:LIVES_IN]->(c), (c:City) RETURN a.name AS a, c.name AS c", BOTH),
    ("AM4", "MATCH (a:Person) MATCH (c:City), (a)-[:LIVES_IN]->(c) WHERE a.age > 26 RETURN a.name AS a, c.name AS c", BOTH),
    ("AM5", "MATCH (a:Person) WHERE a.age < 30 MATCH (c:City), (a)-[:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c", CYPHER),
    ("AM6", "MATCH (a:Person) OPTIONAL MATCH (c:City), (a)-[:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c", BOTH),
    ("AM7", "MATCH (a:Person)-[r:KNOWS]->(b) MATCH (c:Person), (c)<-[r]-(x) RETURN x.name AS x, c.name AS c, r.w AS w", BOTH),
    ("AM8", "MATCH (a:Person) CALL { WITH a MATCH (c:City), (a)-[:LIVES_IN]->(c) RETURN c.name AS c } RETURN a.name AS a, c", BOTH),
    ("AM9", "MATCH (a:Person) MATCH (b:Person), (a)-[:KNOWS]->(b), (b)-[:KNOWS]->(c) RETURN a.name AS a, b.name AS b, c.name AS c", BOTH),
    ("AM10", "MATCH (a:Person WHERE a.age < 30) MATCH (c:City), (a)-[:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c", GQL),
    ("AM11", "MATCH (a:Person) CALL { WITH * MATCH (c:City), (a)-[:LIVES_IN]->(c) RETURN c.name AS c } RETURN a.name AS a, c", BOTH),
    ("AM12", "UNWIND [6, 8] AS w MATCH (a:Person) MATCH (c:City), (a)-[:LIVES_IN {w: w}]->(c) RETURN w, a.name AS a, c.name AS c", BOTH),
]:
    case(case_id, query, languages)

# AN: a vector or text search on a scan that runs for each row of an earlier clause keeps
#     those rows (it checks the condition per row): a second MATCH, a comma-separated part,
#     AND and OR of both kinds, an UNWIND; AN9 and AN10 search without input (unchanged)
for case_id, query in [
    ("AN1", "MATCH (f:File) MATCH (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) > 0.5 RETURN f.name AS f, d.name AS d"),
    ("AN2", "MATCH (f:File) MATCH (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) > 0.5 RETURN d.name AS d"),
    ("AN3", "MATCH (f:File), (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) >= 0.75 RETURN f.name AS f, d.name AS d"),
    ("AN4", "MATCH (f:File) MATCH (d:Doc) WHERE text_match(d.body, 'graph') RETURN f.name AS f, d.name AS d"),
    ("AN5", "MATCH (f:File), (d:Doc) WHERE text_score(d.body, 'graph') > 0.0 RETURN f.name AS f, d.name AS d"),
    ("AN6", "MATCH (f:File) MATCH (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) > 0.5 AND text_match(d.body, 'theory') RETURN f.name AS f, d.name AS d"),
    ("AN7", "MATCH (f:File), (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) > 0.9 OR text_match(d.body, 'rust') RETURN f.name AS f, d.name AS d"),
    ("AN8", "UNWIND [3, 19] AS n MATCH (d:Doc) WHERE text_match(d.body, 'graph') RETURN n, d.name AS d"),
    ("AN9", "MATCH (d:Doc) WHERE cosine_similarity(d.emb, [1.0, 0.0]) > 0.5 RETURN d.name AS d"),
    ("AN10", "MATCH (d:Doc) WHERE text_match(d.body, 'graph') RETURN d.name AS d"),
]:
    case(case_id, query, BOTH, "search")

# AO: an aggregate without MATCH aggregates the one row a query starts from (it failed with
#     "Empty plan")
for case_id, query, languages in [
    ("AO1", "RETURN count(*) AS c", BOTH),
    ("AO2", "RETURN 3 AS x, count(*) AS c", BOTH),
    ("AO3", "CALL { RETURN count(*) AS c } RETURN c", BOTH),
    ("AO4", "WITH count(*) AS c WHERE c > 0 RETURN c", CYPHER),
]:
    case(case_id, query, languages)

# AP: a part of a MATCH that shares a node with an earlier part goes on from the rows
#     before it when its property map or inline WHERE reads one of their values: an unwound
#     value (AP1 to AP3, AP5 in GQL), or a node of another part (AP4); it was matched on its
#     own without that value and found nothing. AP6: OPTIONAL MATCH, which already worked
for case_id, query, languages in [
    ("AP1", "UNWIND [6, 8] AS w MATCH (c:City), (c)<-[:LIVES_IN {w: w}]-(a) RETURN w, a.name AS a, c.name AS c", BOTH),
    ("AP2", "UNWIND [6, 8] AS w MATCH (c:City), (a)-[:LIVES_IN {w: w}]->(c) RETURN w, a.name AS a, c.name AS c", BOTH),
    ("AP3", "UNWIND [25, 28] AS g MATCH (c:City), (c)<-[:LIVES_IN]-(a {age: g}) RETURN g, a.name AS a, c.name AS c", BOTH),
    ("AP4", "MATCH (x:Person {name: 'Gus'}), (c:City), (c)<-[:LIVES_IN {years: x.age - 22}]-(a) RETURN x.name AS x, a.name AS a, c.name AS c", BOTH),
    ("AP5", "UNWIND [6, 8] AS w MATCH (c:City), (c)<-[r:LIVES_IN WHERE r.w = w]-(a) RETURN w, a.name AS a, c.name AS c", GQL),
    ("AP6", "UNWIND [6, 7, 9] AS w OPTIONAL MATCH (c:City {name: 'Berlin'}), (c)<-[:LIVES_IN {w: w}]-(a) RETURN w, a.name AS a", BOTH),
]:
    case(case_id, query, languages)

# AR: path semantics. A path variable binds the whole path of a pattern of several edge
#     patterns (AR1 to AR4; it held the last hop only, or failed); DIFFERENT EDGES binds no
#     edge twice and a path mode holds for the whole path (AR5 to AR8; both were ignored);
#     a shortest-path search binds its edge variable, keeps the edge pattern's WHERE in the
#     search, and takes an edge bound before (AR9 to AR13)
for case_id, query, languages in [
    ("AR1", "MATCH p = (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN a.name AS a, c.name AS c, length(p) AS len, [n IN nodes(p) | n.name] AS names", BOTH),
    ("AR2", "MATCH p = (a)-[:KNOWS]->()-[:KNOWS]->(c) RETURN a.name AS a, c.name AS c, length(p) AS len", BOTH),
    ("AR3", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS]->(b)-[:KNOWS]->{1,2}(c) RETURN [n IN nodes(p) | n.name] AS names, length(p) AS len", GQL),
    ("AR4", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS]->(b)-[:KNOWS*1..2]->(c) RETURN [n IN nodes(p) | n.name] AS names, length(p) AS len", CYPHER),
    ("AR5", "MATCH DIFFERENT EDGES (a)-[e1:KNOWS]->(b), (a)-[e2:KNOWS]->(c) RETURN a.name AS a, b.name AS b, c.name AS c", GQL),
    ("AR6", "MATCH TRAIL (a)-[:KNOWS]-(b)-[:KNOWS]-(c) RETURN count(*) AS c", GQL),
    ("AR7", "MATCH ACYCLIC (a)-[:KNOWS]-(b)-[:KNOWS]-(c)-[:KNOWS]-(d) RETURN count(*) AS c", GQL),
    ("AR8", "MATCH REPEATABLE ELEMENTS TRAIL (a)-[:KNOWS]-(b)-[:KNOWS]-(c) RETURN count(*) AS c", GQL),
    ("AR9", "MATCH p = ANY SHORTEST (a:Person {name: 'Alix'})-[e:KNOWS]->{1,4}(b:Person {name: 'Mia'}) RETURN [x IN e | x.w] AS ws, [n IN nodes(p) | n.name] AS names", GQL),
    ("AR10", "MATCH p = shortestPath((a:Person {name: 'Alix'})-[r:KNOWS*]->(b:Person {name: 'Mia'})) RETURN [x IN r | x.w] AS ws, [n IN nodes(p) | n.name] AS names", CYPHER),
    ("AR11", "MATCH p = ANY SHORTEST (a:Person {name: 'Alix'})-[e:KNOWS WHERE e.w <> 5]->{1,4}(b:Person {name: 'Mia'}) RETURN length(p) AS len", GQL),
    ("AR12", "MATCH ()-[e:KNOWS]->() MATCH ANY SHORTEST (x)-[e]->(y) RETURN e.w AS w, x.name AS x, y.name AS y", GQL),
    ("AR13", "MATCH p = ALL SHORTEST (a:Person {name: 'Alix'})-[:KNOWS]-+(b:Person {name: 'Vincent'}) RETURN [n IN nodes(p) | n.name] AS names", GQL),
]:
    case(case_id, query, languages)

# AV: `=` finds the same rows with and without a property index, in every plan that runs it
#     (#535): a constant key with and without a label, an IN list, a key from the row, a key
#     after a clause, and an id() from a string. A string never equals a number (since
#     0.6.2), and `=` finds numbers within EPSILON equal; the lookups of an index found
#     their exact value only, and a constant key on a label scan without an index used a
#     stricter `=` of its own. AV1 to AV8 without an index, AV9 to AV16 with one
#     An IN list in an AND chain takes the index too (#456): AV17 and AV18 without one, AV19
#     and AV20 with one
for case_id, query, fixture in [
    ("AV1", "MATCH (d:Doc) WHERE d.p = 42 RETURN d.n AS n", "mixed"),
    ("AV2", "MATCH (d:Doc) WHERE d.p = 42.0 RETURN d.n AS n", "mixed"),
    ("AV3", "MATCH (d:Doc) WHERE d.p = '042' RETURN d.n AS n", "mixed"),
    ("AV4", "MATCH (d:Doc) WHERE d.p IN [42, 0.3] RETURN d.n AS n", "mixed"),
    ("AV5", "UNWIND [42.0, 0.3] AS k MATCH (d:Doc) WHERE d.p = k RETURN k, d.n AS n", "mixed"),
    ("AV6", "MATCH (o:Other) MATCH (d:Doc) WHERE d.p = 0.3 RETURN d.n AS n", "mixed"),
    ("AV7", "MATCH (d) WHERE d.p = 42 RETURN d.n AS n", "mixed"),
    ("AV8", "MATCH (a:Doc {n: 'int'}) MATCH (b:Doc) WHERE id(b) = toString(id(a)) RETURN b.n AS n", "mixed"),
    ("AV9", "MATCH (d:Doc) WHERE d.p = 42 RETURN d.n AS n", "mixed_indexed"),
    ("AV10", "MATCH (d:Doc) WHERE d.p = 42.0 RETURN d.n AS n", "mixed_indexed"),
    ("AV11", "MATCH (d:Doc) WHERE d.p = '042' RETURN d.n AS n", "mixed_indexed"),
    ("AV12", "MATCH (d:Doc) WHERE d.p IN [42, 0.3] RETURN d.n AS n", "mixed_indexed"),
    ("AV13", "UNWIND [42.0, 0.3] AS k MATCH (d:Doc) WHERE d.p = k RETURN k, d.n AS n", "mixed_indexed"),
    ("AV14", "MATCH (o:Other) MATCH (d:Doc) WHERE d.p = 0.3 RETURN d.n AS n", "mixed_indexed"),
    ("AV15", "MATCH (d) WHERE d.p = 42 RETURN d.n AS n", "mixed_indexed"),
    ("AV16", "MATCH (a:Doc {n: 'int'}) MATCH (b:Doc) WHERE id(b) = toString(id(a)) RETURN b.n AS n", "mixed_indexed"),
    ("AV17", "MATCH (d:Doc) WHERE d.p IN [42, 0.3, 'abc'] AND d.n <> 'float' RETURN d.n AS n", "mixed"),
    ("AV18", "MATCH (d) WHERE d.n STARTS WITH 's' AND d.p IN ['42', 0.3] RETURN d.n AS n", "mixed"),
    ("AV19", "MATCH (d:Doc) WHERE d.p IN [42, 0.3, 'abc'] AND d.n <> 'float' RETURN d.n AS n", "mixed_indexed"),
    ("AV20", "MATCH (d) WHERE d.n STARTS WITH 's' AND d.p IN ['42', 0.3] RETURN d.n AS n", "mixed_indexed"),
]:
    case(case_id, query, BOTH, fixture)

# AW: a statement nested deeper than the stack allows fails with an error that names the
#     limit (#573): 70 levels of parentheses are beyond the nesting limit of 64 (they ran
#     on a large stack and overflowed a small one); 60 levels still run. A chain of AND,
#     OR, XOR or UNION is a balanced tree, so long ones run: an OR of 100 terms (AW2),
#     a UNION ALL of 100 queries (AW5) and an AND of 100 terms (AW6)
for case_id, query in [
    ("AW1", "RETURN " + "(" * 70 + "3" + ")" * 70 + " AS v"),
    ("AW2", "MATCH (a:Person) WHERE " + " OR ".join(f"a.age = {i}" for i in range(100)) + " RETURN count(*) AS c"),
    ("AW3", "RETURN " + "(" * 60 + "3" + ")" * 60 + " AS v"),
    ("AW4", "MATCH (a:Person) WHERE " + " OR ".join(f"a.age = {i}" for i in range(25, 85)) + " RETURN count(*) AS c"),
    ("AW5", " UNION ALL ".join(f"RETURN {i} AS v" for i in range(100))),
    ("AW6", "MATCH (a:Person) WHERE " + " AND ".join(f"a.age <> {i}" for i in range(100)) + " RETURN count(*) AS c"),
]:
    case(case_id, query)
# AX: a Cypher chain of comparisons is their conjunction, `a < b <= c` is `a < b AND b <= c`
#     (AX1 to AX4; it was null, so a WHERE dropped every row), and GQL rejects one (AX5);
#     datetime({epochMillis: n}) and datetime({epochSeconds: n}) are instants (AX6, AX7) and
#     a temporal value's components read like properties (AX8 to AX10); both were null
for case_id, query, languages in [
    ("AX1", "MATCH (p:Person) WHERE 25 <= p.age < 35 RETURN p.name AS name", CYPHER),
    ("AX2", "RETURN 1 <= 2 < 3 AS a, 3 > 19 >= 1 AS b, 3 <> 19 <> 3 AS c, 1 < null < 3 AS d, 19 < 3 < null AS e", CYPHER),
    ("AX3", "MATCH (p:Person) RETURN sum(CASE WHEN 25 <= p.age < 35 THEN 1 ELSE 0 END) AS inside", CYPHER),
    ("AX4", "MATCH (a)-[k:KNOWS]->(b) WHERE 2012 <= k.since < 2020 RETURN a.name AS a, b.name AS b, k.since AS since", CYPHER),
    ("AX5", "RETURN 1 <= 2 < 3 AS a", GQL),
    ("AX6", "RETURN datetime({epochMillis: 1590433388088}) = datetime('2020-05-25T19:03:08.088Z') AS millis, datetime({epochSeconds: 1590364800}) = datetime('2020-05-25T00:00:00Z') AS seconds", BOTH),
    ("AX7", "MATCH (p:Person) RETURN p.name AS name, month(datetime({epochMillis: p.age * 86400000})) AS m, day(datetime({epochMillis: p.age * 86400000})) AS d", BOTH),
    ("AX8", "WITH date('2020-05-25') AS d RETURN d.year AS y, d.quarter AS q, d.month AS m, d.week AS w, d.day AS dd, d.dayOfWeek AS dow, d.ordinalDay AS od", CYPHER),
    ("AX9", "MATCH (p:Person) WITH p, datetime({epochMillis: p.age * 86400000}) AS b WHERE b.month = 1 AND b.day > 28 RETURN p.name AS name, b.day AS day, b.epochSeconds AS s", CYPHER),
    ("AX10", "WITH duration({years: 1, months: 3, days: 19, hours: 3, minutes: 8}) AS d RETURN d.years AS y, d.months AS m, d.monthsOfYear AS moy, d.weeks AS w, d.minutes AS mi, d.minutesOfHour AS moh", CYPHER),
]:
    case(case_id, query, languages)

# AY: DISTINCT in the statistical aggregates (stDev, stDevP, variance, the percentiles and
#     the binary set functions) drops the copies of a value or a pair before the aggregate
#     sees them; they counted every copy (AY1 to AY3, AY7). In GQL an aggregate in HAVING is
#     computed per group, also one the RETURN list does not compute (AY4, AY5; there were no
#     rows), and GROUP BY without an aggregate gives one row per group (AY6; it was ignored);
#     HAVING reads a grouping key by its text or its alias (AY8; there were no rows)
for case_id, query, languages in [
    ("AY1", "MATCH (a:Person)-[:KNOWS]->(b) RETURN stDev(DISTINCT a.age) AS s, stDevP(DISTINCT a.age) AS p, stDev(a.age) AS plain", BOTH),
    ("AY2", "MATCH (a:Person)-[:KNOWS]->(b) RETURN percentileDisc(DISTINCT a.age, 0.25) AS d, percentileCont(DISTINCT a.age, 0.5) AS c", BOTH),
    ("AY3", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name IN ['Alix', 'Gus'] AS front, variance(DISTINCT a.age) AS v", BOTH),
    ("AY4", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS a, count(*) AS c GROUP BY a.name HAVING count(*) > 1", GQL),
    ("AY5", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS a GROUP BY a.name HAVING min(b.age) < 30", GQL),
    ("AY6", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS a GROUP BY a.name", GQL),
    ("AY7", "MATCH (a:Person)-[:KNOWS]->(b) RETURN regr_count(DISTINCT a.age, a.age) AS n, covar_pop(DISTINCT a.age, a.age) AS c", GQL),
    ("AY8", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS who, count(*) AS c GROUP BY a.name HAVING who <> 'Alix' AND a.name <> 'Gus'", GQL),
]:
    case(case_id, query, languages)

# AZ: values of earlier clauses inside an OPTIONAL MATCH and a comma MATCH. An OPTIONAL
#     MATCH keeps every row: a property map or WHERE that reads an imported value in a CALL
#     subquery (AZ2 to AZ4) or the start of a shortest path (AZ12, AZ13) matched nothing or
#     dropped the row; a WHERE on a list of a WITH with a name the WITH dropped (AZ5, LDBC
#     IC5; AZ6 its GQL form inside the pattern, AZ17 a condition on that name alone), on a
#     node both sides name (AZ7), only on earlier values (AZ8) or on none (AZ9) filtered
#     the rows. GQL's FILTER filters every row (AZ10, AZ11), and so does a WHERE after a
#     questioned edge (AZ14). A later comma part reads a value of the WITH before it (AZ15,
#     AZ16, LDBC IC6); AZ1 already worked
for case_id, query, languages in [
    ("AZ1", "UNWIND [25, 40, 88] AS x OPTIONAL MATCH (p:Person {age: x}) RETURN x, p.name AS p", BOTH),
    ("AZ2", "UNWIND [25, 88] AS x CALL (x) { OPTIONAL MATCH (p:Person {age: x}) RETURN p.name AS p } RETURN x, p", BOTH),
    ("AZ3", "UNWIND [25, 88] AS x CALL { WITH * OPTIONAL MATCH (p:Person WHERE p.age = x) RETURN p.name AS p } RETURN x, p", GQL),
    ("AZ4", "UNWIND [25, 88] AS x CALL { WITH x OPTIONAL MATCH (p:Person) WHERE p.age = x RETURN p.name AS p } RETURN x, p", CYPHER),
    ("AZ5", "MATCH (c:City) MATCH (friend:Person {name: 'Gus'}) WITH c, collect(friend) AS friends OPTIONAL MATCH (friend)-[:LIVES_IN]->(c) WHERE friend IN friends RETURN c.name AS c, count(friend) AS n", CYPHER),
    ("AZ6", "MATCH (c:City) MATCH (friend:Person {name: 'Gus'}) WITH c, collect(friend) AS friends OPTIONAL MATCH (friend WHERE friend IN friends)-[:LIVES_IN]->(c) RETURN c.name AS c, count(friend) AS n", GQL),
    ("AZ7", "MATCH (c:City) OPTIONAL MATCH (p:Person)-[:LIVES_IN]->(c) WHERE c.name = 'Berlin' RETURN c.name AS c, p.name AS p", BOTH),
    ("AZ8", "MATCH (c:City) OPTIONAL MATCH (p:Person {name: 'Mia'}) WHERE c.name = 'Paris' RETURN c.name AS c, p.name AS p", BOTH),
    ("AZ9", "MATCH (c:City) OPTIONAL MATCH (p:Person)-[:LIVES_IN]->(c) WHERE 3 = 19 RETURN c.name AS c, p.name AS p", BOTH),
    ("AZ10", "MATCH (c:City) OPTIONAL MATCH (p:Person)-[:LIVES_IN]->(c) FILTER c.name = 'Berlin' RETURN c.name AS c, p.name AS p", GQL),
    ("AZ11", "MATCH (c:City) OPTIONAL MATCH (p:Person)-[:LIVES_IN]->(c) FILTER p.name = 'Gus' RETURN c.name AS c, p.name AS p", GQL),
    ("AZ12", "UNWIND ['Alix', 'Jules'] AS n OPTIONAL MATCH p = shortestPath((a:Person {name: n})-[:KNOWS*]->(b:Person {name: 'Vincent'})) RETURN n, length(p) AS hops", CYPHER),
    ("AZ13", "UNWIND ['Alix', 'Jules'] AS n OPTIONAL MATCH p = ANY SHORTEST (a:Person {name: n})-[:KNOWS]->+(b:Person {name: 'Vincent'}) RETURN n, length(p) AS hops", GQL),
    ("AZ14", "MATCH (a:Person)-[:KNOWS]->?(b) WHERE b.name = 'Gus' RETURN a.name AS a, b.name AS b", GQL),
    ("AZ15", "MATCH (v:Person {name: 'Vincent'}) WITH v.age AS age MATCH (a:Person {name: 'Gus'}), (a)-[:KNOWS]->(b:Person {age: age}) RETURN b.name AS b", BOTH),
    ("AZ16", "MATCH (:Person {name: 'Gus'})-[r:KNOWS]->() WITH r.since AS y MATCH (a:Person), (a)-[:KNOWS {since: y}]->(b) RETURN a.name AS a, b.name AS b", BOTH),
    ("AZ17", "MATCH (c:City), (p:Person) WITH c, count(p) AS people OPTIONAL MATCH (p)-[:LIVES_IN]->(c) WHERE p.age = 25 RETURN c.name AS c, people, p.name AS p", CYPHER),
]:
    case(case_id, query, languages)

# BB: what type DDL declares (fixture `typed`). An edge type's default fills a property
#     an insert left out, as a node type's does (BB1; the edge had no `km`); a graph type
#     in the brace form declares its element types with their properties (BB2, BB3; it
#     declared their names only)
for case_id, query, languages in [
    ("BB1", "MATCH (a:City)-[r:ROUTE]->(b:City) RETURN a.name AS a, r.km AS km, b.country AS country", BOTH),
    ("BB2", "SHOW NODE TYPES", GQL),
    ("BB3", "SHOW EDGE TYPES", GQL),
]:
    case(case_id, query, languages, fixture="typed")

# BC: path search prefixes. ANY keeps one path per pair of endpoints and input row (BC1 to
#     BC4, BC10; it kept one row in total, and `p = ANY` and ANY k were ignored), with the
#     edge pattern's WHERE checked before it selects (BC4); `p = TRAIL (...)` is the path
#     mode of one pattern (BC5; a syntax error); SHORTEST k and SHORTEST k GROUPS keep k
#     paths or groups per pair (BC6, BC7; one path); a search prefix's path mode restricts
#     the paths it selects among (BC8; ignored), BC9 the WALK control
for case_id, query, languages in [
    ("BC1", "MATCH ANY (a:Person)-[:KNOWS]->{1,3}(b) RETURN a.name AS a, b.name AS b", GQL),
    ("BC2", "MATCH p = ANY 2 (a:Person {name: 'Alix'})-[:KNOWS]-{1,3}(b) RETURN b.name AS b, count(*) AS n", GQL),
    ("BC3", "UNWIND [1, 1] AS x MATCH ANY (a:Person {name: 'Alix'})-[:KNOWS]->{1,2}(b) RETURN x, b.name AS b", GQL),
    ("BC4", "MATCH p = ANY (a:Person {name: 'Alix'})-[e:KNOWS WHERE e.w > 1]->{1,3}(b) RETURN b.name AS b, [x IN e | x.w] AS ws", GQL),
    ("BC5", "MATCH p = TRAIL (a:Person {name: 'Alix'})-[:KNOWS]-{1,3}(b:Person {name: 'Vincent'}) RETURN length(p) AS len", GQL),
    ("BC6", "MATCH p = SHORTEST 2 (a:Person {name: 'Alix'})-[:KNOWS]-{1,4}(b:Person) RETURN b.name AS b, length(p) AS len", GQL),
    ("BC7", "MATCH p = SHORTEST 2 GROUPS (a:Person {name: 'Alix'})-[:KNOWS]-{1,4}(b:Person) RETURN b.name AS b, length(p) AS len", GQL),
    ("BC8", "MATCH p = ANY SHORTEST TRAIL (a:Person {name: 'Alix'})-[:KNOWS]-{3,}(b:Person {name: 'Gus'}) RETURN length(p) AS len", GQL),
    ("BC9", "MATCH p = ANY SHORTEST (a:Person {name: 'Alix'})-[:KNOWS]-{3,}(b:Person {name: 'Gus'}) RETURN length(p) AS len", GQL),
    ("BC10", "MATCH ANY (a:Person)-[e:KNOWS]->(b) RETURN a.name AS a, b.name AS b", GQL),
]:
    case(case_id, query, languages)

# BD: GQL statements in any order (#483). An ORDER BY and LIMIT (or OFFSET) before the
#     result statement cut the rows the statements after them read (BD1 to BD4, BD11,
#     BD12 on `chain`); a WHERE or FILTER between MATCH statements filters the rows so far
#     (BD5 to BD8); a statement may start with LET or FILTER, and a WITH may follow a FOR
#     (BD9, BD10). All were syntax errors in GQL; BD2 and BD3 also run in Cypher
for case_id, query, languages, fixture in [
    ("BD1", "MATCH (p:Person) ORDER BY p.age DESC LIMIT 2 MATCH (p)-[:KNOWS]->(f) RETURN p.name AS p, f.name AS f", GQL, "social"),
    ("BD2", "MATCH (p:Person) WITH p ORDER BY p.age DESC LIMIT 2 MATCH (p)-[:KNOWS]->(f) RETURN p.name AS p, f.name AS f", BOTH, "social"),
    ("BD3", "MATCH (p:Person) WITH p LIMIT 1 RETURN count(*) AS c", BOTH, "social"),
    ("BD4", "MATCH (p:Person) ORDER BY p.age OFFSET 1 LIMIT 2 RETURN p.name AS name", GQL, "social"),
    ("BD5", "MATCH (a:Person) WHERE a.age > 29 MATCH (a)-[:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c", GQL, "social"),
    ("BD6", "MATCH (a:Person) FILTER a.age > 29 OPTIONAL MATCH (a)-[:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c", GQL, "social"),
    ("BD7", "MATCH (a:Person) WHERE a.age < 30 CALL (a) { MATCH (a)-[:KNOWS]->(b) RETURN b.name AS b } RETURN a.name AS a, b", GQL, "social"),
    ("BD8", "MATCH (s:Person) WHERE s.age IN [25, 28] LET x = s.name RETURN x", GQL, "social"),
    ("BD9", "LET x = 19 FILTER x > 3 RETURN x + 3 AS y", GQL, "social"),
    ("BD10", "FOR x IN [3, 19, 88] WITH x WHERE x > 3 RETURN x", GQL, "social"),
    ("BD11", "MATCH (n:N) ORDER BY n.i DESC LIMIT 3 MATCH (n)<-[:NEXT]-(m) RETURN n.i AS n, m.i AS m", GQL, "chain"),
    ("BD12", "MATCH (n:N) WHERE n.m = 3 ORDER BY n.i SKIP 700 LIMIT 2 RETURN n.i AS i", GQL, "chain"),
]:
    case(case_id, query, languages, fixture)

# BE: nodes and edges keep their kind inside list and map values (BE1 to BE5: a list or
#     map literal held their IDs, so `{msg: m}.msg.name` was null and RETURN gave numbers;
#     BE3 is the shape of LDBC SNB IC7), startNode and endNode return nodes (BE6; their
#     properties were an error), a returned path holds its nodes and edges (BE7, BE8; it
#     held IDs, and a grouped path became the text `Path(2 nodes, 1 edges)`), and size() of
#     a string counts characters (BE9; it counted UTF-8 bytes)
for case_id, query, languages in [
    ("BE1", "MATCH (a:Person {name: 'Jules'})-[r:KNOWS]->(b) WITH [a, r, b, 3] AS l RETURN l, l[0].w AS aw, l[1].w AS rw, l[2].name AS b", BOTH),
    ("BE2", "MATCH (m:Person {name: 'Mia'})<-[r:KNOWS]-() WITH {msg: m, e: r, t: 19} AS x RETURN x, x.msg.name AS n, x.msg.w AS mw, x.e.w AS ew", BOTH),
    ("BE3", "MATCH (a:Person)-[k:KNOWS]->(b) WITH a, b, k.w AS w ORDER BY w DESC WITH a, head(collect({msg: b, w: w})) AS latest RETURN a.name AS a, latest.msg.name AS msg, latest.msg.w AS mw, latest.w AS w", CYPHER),
    ("BE4", "MATCH (a:Person)-[:KNOWS]->(b) WITH {p: a} AS x, count(b) AS c RETURN x, x.p.w AS w, c", BOTH),
    ("BE5", "MATCH (a:Person)-[r:LIVES_IN]->(c) WITH collect({p: a, e: r}) AS xs UNWIND xs AS x RETURN x, x.p.name AS p, x.e.w AS w", BOTH),
    ("BE6", "MATCH ()-[r:LIVES_IN]->() RETURN startNode(r) AS s, startNode(r).w AS sw, endNode(r).name AS e, labels(endNode(r)) AS l", BOTH),
    ("BE7", "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->()-[:LIVES_IN]->() RETURN p", BOTH),
    ("BE8", "MATCH p = (:Person {name: 'Jules'})-[:KNOWS]->() RETURN p, count(*) AS c", BOTH),
    ("BE9", "MATCH (c:City) RETURN c.name AS name, size(c.name + 'ň') AS chars, size('🌷') AS tulip", BOTH),
]:
    case(case_id, query, languages)
# BF: a filter reaches the scan or seek of its own variable. A target the WHERE pins by
#     ID (BF1 to BF3, BF6, BF7; in GQL the WHERE of the node pattern, BF11 to BF17, as
#     GQL does not read a WHERE after a MATCH that follows a WITH) or by an indexed key
#     (BF208, BF209) starts its expand, which follows the edges back to the source;
#     RETURN * keeps the columns in their order (BF7, BF17). A WHERE after an OPTIONAL
#     MATCH and a WITH filters the rows: its conjunct on the earlier clauses filters them
#     first, the one on the optional side stays above the join (BF4, BF5). Endpoints
#     pinned by row keys are each sought (BF10). These were slower before, the rows are
#     the same
for case_id, query, languages in [
    ("BF1", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)-[r]->(tgt) WHERE id(tgt) = gid RETURN src.name AS s, r.w AS w", CYPHER),
    ("BF2", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)<-[r]-(tgt) WHERE id(tgt) = gid RETURN src.name AS s, type(r) AS t", CYPHER),
    ("BF3", "MATCH (p:Person) WHERE p.name IN ['Gus', 'Mia'] WITH collect(id(p)) AS ids MATCH (src)-[r]-(tgt) WHERE id(tgt) IN ids RETURN src.name AS s, tgt.name AS t, r.w AS w", CYPHER),
    ("BF4", "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(c) WITH p, c WHERE p.age > 26 AND c IS NULL RETURN p.name AS p", BOTH),
    ("BF5", "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(c) WITH p, c WHERE c.name = 'Amsterdam' AND p.age > 20 RETURN p.name AS p, c.name AS c", BOTH),
    ("BF6", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)-[:KNOWS]->(tgt)-[:LIVES_IN]->(c) WHERE id(tgt) = gid RETURN src.name AS s, c.name AS c", CYPHER),
    ("BF7", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)-[r:KNOWS]->(tgt) WHERE id(tgt) = gid RETURN *", CYPHER),
    ("BF10", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) UNWIND [{src: id(a), dst: id(b)}, {src: id(b), dst: id(a)}] AS row MATCH (s), (d) WHERE id(s) = row.src AND id(d) = row.dst RETURN s.name AS s, d.name AS d", BOTH),
    ("BF11", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)-[r]->(tgt WHERE id(tgt) = gid) RETURN src.name AS s, r.w AS w", GQL),
    ("BF12", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)<-[r]-(tgt WHERE id(tgt) = gid) RETURN src.name AS s, type(r) AS t", GQL),
    ("BF13", "MATCH (p:Person) WHERE p.name IN ['Gus', 'Mia'] WITH collect(id(p)) AS ids MATCH (src)-[r]-(tgt WHERE id(tgt) IN ids) RETURN src.name AS s, tgt.name AS t, r.w AS w", GQL),
    ("BF16", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)-[:KNOWS]->(tgt WHERE id(tgt) = gid)-[:LIVES_IN]->(c) RETURN src.name AS s, c.name AS c", GQL),
    ("BF17", "MATCH (g:Person {name: 'Gus'}) WITH id(g) AS gid MATCH (src)-[r:KNOWS]->(tgt WHERE id(tgt) = gid) RETURN *", GQL),
]:
    case(case_id, query, languages)
for fixture, offset in [("labels", 100), ("labels_indexed", 200)]:
    for number, query in [
        (8, "MATCH (src)-[h:HAS]->(g) WHERE g.id IN ['g0', 'g2', 'g7'] RETURN src.id AS s, g.id AS g, h.w AS w"),
        (9, "UNWIND ['g1', 'r1'] AS k MATCH (src)-[h]-(g) WHERE g.id = k RETURN k, src.id AS s"),
    ]:
        case(f"BF{offset + number}", query, BOTH, fixture)
# BG: Cypher translator fixes. exists() of a pattern is true when the pattern has a match
#     for the row (BG1, BG2; it was true for every row); a pattern comprehension reads the
#     row's variables at either end of its pattern and in its filters, and starts from a
#     node of its own when the row binds none (BG3, BG4 failed with Undefined variable
#     imported into CALL; BG5 matched any node at the bound end); the ORDER BY of a WITH
#     that neither aggregates nor is DISTINCT reads its input's variables (BG6, BG7 failed
#     with Undefined variable); a variable named like an anonymous one is the user's (BG9;
#     it matched only self-loops); `*` takes more items after it (BG10, BG11; a syntax
#     error); an aggregate in the ORDER BY of a projection that does not aggregate is an
#     error (BG12 failed with Empty plan, BG13 sorted as if it were not there); after an
#     aggregating RETURN, a key that repeats a returned expression sorts by its column
#     (BG14 sorted as if the key were not there, BG15 failed with an internal error)
for case_id, query, languages in [
    ("BG1", "MATCH (p:Person) RETURN p.name AS name, exists((p)-[:LIVES_IN]->()) AS lives", CYPHER),
    ("BG2", "MATCH (p:Person) WHERE NOT exists((p)-[:KNOWS]->(:Person {name: 'Gus'})) RETURN p.name AS name", CYPHER),
    ("BG3", "RETURN [(a:Person)-[:LIVES_IN]->(c:City {name: 'Paris'}) | a.name] AS names", CYPHER),
    ("BG4", "UNWIND [25, 40] AS x RETURN x, [(p:Person {age: x}) | p.name] AS names", CYPHER),
    ("BG5", "MATCH (a:Person), (b:Person) WHERE a.name IN ['Alix', 'Jules'] AND b.name IN ['Gus', 'Mia'] RETURN a.name AS a, b.name AS b, size([(a)-[:KNOWS]->(b) | 1]) AS links", CYPHER),
    ("BG9", "MATCH (_anon_0:Person)-[:KNOWS]->() RETURN _anon_0.name AS name", CYPHER),
    ("BG10", "MATCH (a:Person)-[r:KNOWS]->(b) WITH *, r.since AS since RETURN a.name AS a, since", CYPHER),
    ("BG11", "UNWIND [3, 19] AS x RETURN *, x * 2 AS y", CYPHER),
    ("BG12", "RETURN 3 AS x ORDER BY count(*)", CYPHER),
    ("BG13", "UNWIND [3, 19] AS x RETURN x ORDER BY count(*)", CYPHER),
]:
    case(case_id, query, languages)
ordered("BG6", "MATCH (a:Person) WITH a.name AS name ORDER BY a.age RETURN name", CYPHER)
ordered("BG7", "MATCH (a:Person) WITH a.name AS name ORDER BY a.age DESC SKIP 1 LIMIT 2 RETURN name", CYPHER)
ordered("BG14", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS who, max(b.age) AS oldest ORDER BY max(b.age), who", CYPHER)
ordered("BG15", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS who, count(*) AS c ORDER BY a.name DESC", CYPHER)

# BH: grouping keys and DISTINCT use equivalence, min and max the order of ORDER BY, and
#     UNWIND keeps its list variable. A float key kept its bits as an integer after a
#     WITH (BH1, 1.5 became 4609434218613702656), 3 and 3.0 were two groups and two
#     distinct values (BH3, BH6, BH11), DISTINCT took paths of one length for one path
#     (BH4, BH5: two paths gave 1), min and max of mixed values depended on the input order
#     and did not compare lists (BH7, BH8), and the list variable read null after UNWIND
#     (BH9, BH10). Cypher's two-argument aggregates read their second argument (BH13, null
#     and 0) and listagg and group_concat their separator (BH14, a space)
for case_id, query, languages in [
    ("BH1", "UNWIND [1.5, 1.5, 2.5] AS x WITH x, count(*) AS c RETURN x, c", BOTH),
    ("BH2", "UNWIND [1.5, 1.5, 2.5] AS x RETURN x, count(*) AS c", BOTH),
    ("BH3", "UNWIND [3, 3.0, 19] AS x WITH x, count(*) AS c RETURN x, c", BOTH),
    ("BH4", "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->()-[:KNOWS]->(c) RETURN count(DISTINCT p) AS d, count(p) AS n", BOTH),
    ("BH5", "MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->()-[:KNOWS]->(c) WITH DISTINCT p RETURN count(*) AS d", BOTH),
    ("BH6", "UNWIND [3, 3.0, 19] AS x RETURN DISTINCT x", BOTH),
    ("BH7", "UNWIND ['a', 3, 1] AS x RETURN min(x) AS lo, max(x) AS hi", BOTH),
    ("BH8", "UNWIND [[1, 2], [1], [0, 88]] AS x RETURN min(x) AS lo, max(x) AS hi", BOTH),
    ("BH9", "MATCH (n:Person) WITH collect(n.name) AS names UNWIND names AS x RETURN size(names) AS s, x", BOTH),
    ("BH10", "WITH [3, 19] AS l UNWIND l AS x RETURN l, x", CYPHER),
    ("BH11", "RETURN 3 AS x UNION RETURN 3.0 AS x", BOTH),
    ("BH12", "LET l = [3, 19] FOR x IN l RETURN l, x", GQL),
    ("BH13", "MATCH (p:Person) RETURN covar_pop(p.age, p.age) AS c, regr_count(p.age, p.age) AS n", BOTH),
    ("BH14", "UNWIND ['Alix', 'Gus'] AS n RETURN listagg(n) AS a, group_concat(n, '|') AS g, group_concat(n) AS s", BOTH),
]:
    case(case_id, query, languages)

# BI: quantified paths. The element pattern WHERE of a quantified edge holds for each edge
#     (BI1, BI2 with an earlier variable; there were no rows); an aggregate over a group
#     variable is computed per path (BI3 to BI5: every internal column and a sum of 0.0,
#     or an undefined variable); a SIMPLE path ends once back at its start (BI6; it went
#     on); `length` reads a path a WITH passed on or an UNWIND gave, and a string (BI7 to
#     BI9; an undefined `_path_length_` column), and an unaliased `length(p)` is named so
#     (BI10; it was `_path_length_p`); a range whose upper bound is below its lower bound
#     is a syntax error in GQL, as `{3,1}` is (BI11), and matches nothing in Cypher, as
#     openCypher defines it (BI12; 0.6.0 read `*3..1` as `*3` in both)
for case_id, query, languages in [
    ("BI1", "MATCH (a:Person)-[e:KNOWS WHERE e.w > 1]->{1,3}(b) RETURN a.name AS a, b.name AS b, [x IN e | x.w] AS ws", GQL),
    ("BI2", "UNWIND [1, 3] AS lim MATCH (a:Person {name: 'Alix'})-[e:KNOWS WHERE e.w > lim]->{1,3}(b) RETURN lim, b.name AS b, [x IN e | x.w] AS ws", GQL),
    ("BI3", "MATCH (a:Person {name: 'Alix'})-[e:KNOWS]->{1,3}(b) RETURN b.name AS b, sum(e.w) AS total, max(e.w) AS high", GQL),
    ("BI4", "MATCH (a:Person {name: 'Alix'})-[e:KNOWS]->{1,3}(b) RETURN sum(e.w)", GQL),
    ("BI5", "MATCH (a:Person {name: 'Alix'})-[e:KNOWS]->{1,3}(b) RETURN sum(e.w) > 4 AS long, count(*) AS paths", GQL),
    ("BI6", "MATCH SIMPLE (a:Person {name: 'Alix'})-[:KNOWS]-{1,4}(b) RETURN b.name AS b", GQL),
    ("BI7", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS*1..3]->(b) WITH b, p WHERE length(p) >= 2 RETURN b.name AS b, length(p) AS len", BOTH),
    ("BI8", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS*1..2]->(b) WITH collect(p) AS ps UNWIND ps AS u RETURN length(u) AS len, [n IN nodes(u) | n.name] AS names", BOTH),
    ("BI9", "UNWIND ['Amsterdam', 'Paris'] AS s RETURN s, length(s) AS len", BOTH),
    ("BI10", "MATCH p = (a:Person {name: 'Jules'})-[:KNOWS]->(b) RETURN length(p)", BOTH),
    ("BI11", "MATCH (a:Person {name: 'Vincent'})-[:KNOWS*3..1]->(b) RETURN b.name AS b", GQL),
    ("BI12", "MATCH (a:Person {name: 'Vincent'})-[:KNOWS*3..1]->(b) RETURN b.name AS b", CYPHER),
]:
    case(case_id, query, languages)
# BJ: Cypher binds a relationship once per MATCH (openCypher 9, relationship uniqueness),
#     as GQL's MATCH DIFFERENT EDGES does: two patterns never take one relationship (BJ1,
#     BJ2; they came back over it), a variable-length relationship follows trails (BJ3
#     went round the triangle for a hundred hops, BJ12 came back to Mia over the edge it
#     left by), as do OPTIONAL MATCH, a pattern comprehension and EXISTS (BJ6 to BJ8).
#     An unbounded pattern in Cypher or a GQL TRAIL ends on its own instead of stopping
#     after a hundred hops (BJ4, BJ5; 0). BJ11 is the control: a directed DISTINCT reaches
#     what it did. GQL's names for anonymous elements are the statement's own (BJ9, the
#     GQL form of BG9), and an undefined variable named like one is undefined (BJ10; an
#     internal error)
for case_id, query, languages, fixture in [
    ("BJ1", "MATCH (a:Person)-[:KNOWS]-(b)-[:KNOWS]-(c) RETURN a.name AS a, b.name AS b, c.name AS c", CYPHER, "social"),
    ("BJ2", "MATCH (a:Person)-[:KNOWS]->(b)<-[:KNOWS]-(c) RETURN a.name AS a, b.name AS b, c.name AS c", CYPHER, "social"),
    ("BJ3", "MATCH (g:Person {name: 'Gus'})-[:KNOWS*]->(c) RETURN c.name AS c", CYPHER, "social"),
    ("BJ4", "MATCH (a:N {i: 0})-[:NEXT*]->(b:N {i: 150}) RETURN count(*) AS c", CYPHER, "chain"),
    ("BJ5", "MATCH TRAIL (a:N {i: 0})-[:NEXT]->{1,}(b:N {i: 150}) RETURN count(*) AS c", GQL, "chain"),
    ("BJ6", "MATCH (m:Person {name: 'Mia'}) OPTIONAL MATCH (m)-[:KNOWS]-(x)-[:KNOWS]-(y) RETURN m.name AS m, x.name AS x, y.name AS y", CYPHER, "social"),
    ("BJ7", "MATCH (m:Person {name: 'Mia'}) RETURN [(m)-[:KNOWS]-(x)-[:KNOWS]-(y) | y.name] AS ys", CYPHER, "social"),
    ("BJ8", "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]-(x)-[:KNOWS]-(p) } RETURN p.name AS p", CYPHER, "social"),
    ("BJ9", "MATCH (_anon_0:Person)-[:KNOWS]->() RETURN _anon_0.name AS name", GQL, "social"),
    ("BJ10", "MATCH (p:Person) RETURN _anon_5", BOTH, "social"),
    ("BJ11", "MATCH (a:Person {name: 'Alix'})-[:KNOWS*]->(b) RETURN DISTINCT b.name AS b", CYPHER, "social"),
    ("BJ12", "MATCH (a:Person {name: 'Mia'})-[:KNOWS*1..2]-(b) RETURN DISTINCT b.name AS b", CYPHER, "social"),
]:
    case(case_id, query, languages, fixture)
# BK: procedure arguments and DFS. A constant expression in a CALL argument runs like its
#     value (BK1, BK9; it ran with the default, or failed as "required"), an integer runs
#     where a float is expected (BK2; damping 1 ran as 0.85), an argument that cannot be
#     evaluated, reads a row or has the wrong type is an error (BK5 to BK7; it ran with the
#     default), and a computed list element is kept (BK8: three elements, so the 2-dimensional
#     index refuses them; 0.0 + 0.0 was dropped and the search ran on two). DFS reports the
#     depth in the DFS tree and its discovery and finish order (BK3, BK4; depth was the
#     finish order)
for case_id, query, languages in [
    ("BK5", "CALL grafeo.pagerank(1 / 0) YIELD score RETURN score", BOTH),
    ("BK6", "MATCH (p:Person {name: 'Alix'}) WITH id(p) AS s CALL grafeo.bfs(s) YIELD node_id RETURN node_id", CYPHER),
    ("BK7", "CALL grafeo.pagerank('high') YIELD score RETURN score", BOTH),
]:
    case(case_id, query, languages)
ordered("BK1", "CALL grafeo.pagerank(0.25 + 0.25, 3 - 2, 0.0001) YIELD node_id, score RETURN node_id, score ORDER BY node_id")
ordered("BK2", "CALL grafeo.pagerank(1, 3) YIELD node_id, score RETURN node_id, score ORDER BY node_id")
ordered("BK3", "CALL grafeo.dfs(0) YIELD node_id, depth RETURN node_id, depth ORDER BY node_id")
ordered("BK4", "CALL grafeo.dfs(0)")
case("BK8", "CALL grafeo.search.vector('Doc', 'emb', [1.0, 0.0, 0.0 + 0.0], 2) YIELD node_id RETURN node_id", BOTH, "search")
ordered("BK9", "CALL grafeo.bfs(0 + 0) YIELD node_id, depth RETURN node_id, depth ORDER BY node_id")
# BM: a list literal has one item per expression and a map literal one entry per key. A
#     property of a null entity or a property the entity does not have was left out, so
#     the list was shorter (BM1 `[]`, BM2 `[35]`, BM5 read the node at the wrong position),
#     `[p.w] = []` matched (BM3), the map lost the key (BM4 `{age: 35}`) and IN was false
#     instead of unknown (BM6). The path without its questioned edge is the path of the
#     rest (BM7, beside the one with it since 0.6.4, see FV)
for case_id, query, languages in [
    ("BM1", "MATCH (p:Person {name: 'Vincent'}) OPTIONAL MATCH (p)-[r:LIVES_IN]->(c:City) RETURN [c.name, r.years] AS l, size([c.name, r.years]) AS s", BOTH),
    ("BM2", "MATCH (p:Person {name: 'Jules'}) RETURN [p.w, p.age] AS l, [p.w, p.age][1] AS second", BOTH),
    ("BM3", "MATCH (p:Person) WHERE [p.w] = [] RETURN p.name AS n", BOTH),
    ("BM4", "MATCH (p:Person {name: 'Jules'}) RETURN {w: p.w, age: p.age} AS m", BOTH),
    ("BM5", "MATCH (p:Person {name: 'Vincent'}) OPTIONAL MATCH (p)-[:LIVES_IN]->(c:City) RETURN [c.name, p][1].name AS n", BOTH),
    ("BM6", "MATCH (p:Person {name: 'Jules'}) RETURN 3 IN [p.w, 19] AS i, 19 IN [p.w, 19] AS j", BOTH),
    ("BM7", "MATCH p = (a:Person {name: 'Jules'})-[:KNOWS]->(b)-[:KNOWS]->?(c) RETURN length(p) AS l, b.name AS b, c.name AS c", GQL),
]:
    case(case_id, query, languages)

# BN: edge types. An edge has one type, so a second `:` is a syntax error that names the
#     quoted type and the alternatives (BN1, BN2: the KNOWS or LIVES_IN edges came back),
#     and so is a conjunction in GQL (BN4); openCypher 9's `:A|:B` writes alternatives
#     (BN3; it failed with "Expected identifier"). An EXISTS whose path ends at a node of
#     the row searches from its start (BN5, BN6: the same rows as the semi-join)
for case_id, query, languages in [
    ("BN1", "MATCH (a:Person)-[:KNOWS:LIVES_IN]->(b) RETURN a.name AS a, b.name AS b", BOTH),
    ("BN2", "MATCH (a:Person {name: 'Alix'})-[:KNOWS:LIVES_IN*1..2]->(b) RETURN DISTINCT b.name AS b", BOTH),
    ("BN3", "MATCH (a:Person)-[:KNOWS|:LIVES_IN]->(b) RETURN a.name AS a, b.name AS b", CYPHER),
    ("BN4", "MATCH (a:Person)-[:KNOWS&LIVES_IN]->(b) RETURN b.name AS b", GQL),
    ("BN5", "MATCH (a:Person {name: 'Alix'}), (b:Person) WHERE EXISTS { MATCH (a)-[:KNOWS*1..3]->(b) } RETURN b.name AS b", BOTH),
    ("BN6", "MATCH (a:Person), (b:Person) WHERE EXISTS { MATCH (a)-[:KNOWS*1..4]-(b) } RETURN a.name AS a, count(b) AS reached", GQL),
]:
    case(case_id, query, languages)

# BO: GQL has `=~`, Cypher's whole-string regular expression match (BO1 to BO3; GQL
#     refused it with "Expected expression"). A pattern that is not a regular
#     expression is an error that names it (BO4; Cypher matched nothing). A call to an
#     unknown function is an error before any row is read (BO5, BO6, BO8; it was null
#     for every row, so the WHERE of BO6 kept none). BO7 is the control: function names
#     in any case still run
for case_id, query, languages in [
    ("BO1", "MATCH (p:Person) WHERE p.name =~ '(A|G).*' RETURN p.name AS n", BOTH),
    ("BO2", "MATCH (p:Person) WHERE NOT p.name =~ '.*(lix|nce).*' RETURN p.name AS n", BOTH),
    ("BO3", "MATCH (p:Person) RETURN p.name AS n, p.name =~ '[A-J].*' AS early", BOTH),
    ("BO4", "MATCH (p:Person) WHERE p.name =~ '(Alix' RETURN p.name AS n", BOTH),
    ("BO5", "MATCH (p:Person) RETURN no_such_function(p.name) AS x", BOTH),
    ("BO6", "MATCH (p:Person) WHERE upperr(p.name) = 'ALIX' RETURN p.name AS n", BOTH),
    ("BO7", "MATCH (p:Person) RETURN toUpper(p.name) AS u, UPPER(p.name) AS v, Size(p.name) AS s", BOTH),
    ("BO8", "MATCH (p:Person) RETURN [x IN [p.name] | lowerr(x)] AS l", BOTH),
]:
    case(case_id, query, languages)

# AS: zoned datetimes compare by their instant with every ordering operator, also against
#     a timestamp (they gave null, and `=` against a timestamp was false); min and max of
#     zoned values are the earliest and latest instant (they returned the first value)
for case_id, query in [
    ("AS1", "RETURN zoned_datetime('2022-01-01T00:00:00+01:00') < zoned_datetime('2021-12-31T23:30:00Z') AS lt, zoned_datetime('2022-01-01T00:00:00+01:00') >= zoned_datetime('2021-12-31T23:00:00Z') AS ge"),
    ("AS2", "RETURN datetime('2024-03-15T10:30:00Z') = zoned_datetime('2024-03-15T11:30:00+01:00') AS eq, datetime('2024-03-15T10:30:00Z') < zoned_datetime('2024-03-15T11:31:00+01:00') AS lt"),
    ("AS3", "UNWIND [zoned_datetime('2024-03-15T10:30:00+01:00'), zoned_datetime('2019-03-15T10:30:00Z')] AS x RETURN min(x) = zoned_datetime('2019-03-15T10:30:00Z') AS lo, max(x) = zoned_datetime('2024-03-15T09:30:00Z') AS hi"),
]:
    case(case_id, query, BOTH, "empty")

# AT: GQL puts nulls last by default in both directions; Cypher keeps them first when
#     descending (openCypher); a top-K keeps the largest values in GQL
for case_id, query in [
    ("AT1", "MATCH (n:Person) RETURN n.name AS name, n.w AS w ORDER BY w DESC, name"),
    ("AT2", "MATCH (n:Person) RETURN n.name AS name ORDER BY n.w DESC LIMIT 3"),
]:
    ordered(case_id, query, BOTH)

# AU: a call of an unknown function, or with a number of arguments the function does not
#     take, fails with its name (it gave null); path_length(p) is the number of edges
for case_id, query in [
    ("AU1", "RETURN nope(1) AS v"),
    ("AU2", "MATCH (n:Person) WHERE toStringOrNull(n.age) = '30' RETURN n.name AS n"),
    ("AU3", "RETURN toUpper('a', 'b') AS v"),
    ("AU4", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS]->(b) RETURN b.name AS b, path_length(p) AS hops"),
]:
    case(case_id, query, BOTH)

# BP: the variables a CALL subquery imports stay in scope after a WITH in its body that
#     leaves them out (#545; it failed with "Undefined variable"): a scope clause, Cypher's
#     importing WITH (BP3), GQL's import of the whole row (BP4), an aggregating WITH whose
#     count over no match is one row (BP2), a WHERE that reads an import (BP5, BP6), an
#     EXISTS that matches from it (BP7: it matched from any node), an imported edge (BP8)
#     and value (BP13), nested and OPTIONAL calls (BP9, BP10), ORDER BY and LIMIT (BP11), a
#     UNION in the body (BP12). BP14: a WITH that binds the import's name to a value of its
#     own; BP15: a variable that is not imported stays out of scope
for case_id, query, languages in [
    ("BP1", "MATCH (a:Person {name: 'Alix'}) CALL (a) { WITH 1 AS x RETURN a.name AS n, a.w AS w, x } RETURN n, w, x", BOTH),
    ("BP2", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) WITH count(b) AS k RETURN a.name AS n, a.w AS w, k } RETURN n, w, k", BOTH),
    ("BP3", "MATCH (a:Person) CALL { WITH a MATCH (a)-[:KNOWS]->(b) WITH count(b) AS k RETURN a.name AS n, k } RETURN n, k", CYPHER),
    ("BP4", "MATCH (a:Person) CALL { MATCH (a)-[:KNOWS]->(b) WITH count(b) AS k RETURN a.name AS n, k } RETURN n, k", GQL),
    ("BP5", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) WITH b WHERE b.age > a.age RETURN b.name AS older } RETURN a.name AS a, older", BOTH),
    ("BP6", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) WITH count(b) AS k WHERE k = 0 OR a.age > 35 RETURN a.name AS n, k } RETURN n, k", BOTH),
    ("BP7", "MATCH (a:Person) CALL (a) { WITH 1 AS x RETURN EXISTS { MATCH (a)-[:LIVES_IN]->(:City) } AS housed } RETURN a.name AS n, housed", BOTH),
    ("BP8", "MATCH (:Person {name: 'Alix'})-[r:KNOWS]->(:Person {name: 'Gus'}) CALL (r) { MATCH (c:City) WITH count(c) AS k RETURN type(r) AS t, r.w AS w, k } RETURN t, w, k", BOTH),
    ("BP9", "MATCH (a:Person) CALL (a) { CALL (a) { MATCH (a)-[:KNOWS]->(b) WITH count(b) AS k RETURN k } WITH k + 1 AS s RETURN a.name AS n, s } RETURN n, s", BOTH),
    ("BP10", "MATCH (a:Person) OPTIONAL CALL (a) { MATCH (a)-[:LIVES_IN]->(c) WITH c RETURN a.name || ' in ' || c.name AS s } RETURN a.name AS a, s", GQL),
    ("BP11", "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b) WITH b ORDER BY b.age DESC LIMIT 1 RETURN a.name AS n, b.name AS f } RETURN n, f", CYPHER),
    ("BP12", "MATCH (a:Person {name: 'Alix'}) CALL (a) { WITH 1 AS x RETURN a.name AS n, x UNION ALL WITH 2 AS x RETURN a.name AS n, x } RETURN n, x", BOTH),
    ("BP13", "UNWIND [3, 19] AS v CALL (v) { MATCH (p:Person) WITH count(p) AS k RETURN v + k AS s } RETURN s", BOTH),
    ("BP14", "MATCH (a:Person {name: 'Alix'}) CALL (a) { WITH 3 AS a RETURN a AS v } RETURN v", BOTH),
    ("BP15", "MATCH (a:Person {name: 'Alix'}), (c:City {name: 'Paris'}) CALL (a) { WITH 1 AS x RETURN c.name AS m } RETURN m", BOTH),
]:
    case(case_id, query, languages)

# BQ: grouping keys beside an aggregate over a property, an expression or a CASE come
#     back as their values, in the groups count(*) alone gives (#589; they came back as 0
#     and every group merged into one): GQL LET keys with GROUP BY (BQ1 to BQ4; BQ3 has
#     the shape of Microsoft Fabric's multi-column grouping example) and a WITH that
#     names the keys (BQ5, BQ6)
for case_id, query, languages, is_ordered in [
    ("BQ1", "MATCH (p:Person) LET older = p.age > 28 LET weighted = p.w IS NOT NULL RETURN older, weighted, count(*) AS n, avg(p.age) AS a GROUP BY older, weighted", GQL, False),
    ("BQ2", "MATCH (a:Person)-[k:KNOWS]-(b:Person) LET who = a.name RETURN who, count(*) AS n, avg(b.age) AS age, min(k.since) AS first, max(b.w) AS w GROUP BY who", GQL, False),
    ("BQ3", "MATCH (p:Person) LET older = p.age > 28 LET weighted = p.w IS NOT NULL RETURN older, weighted, count(*) AS n, avg(p.age) AS a, min(p.name) AS first, max(p.w) AS w GROUP BY older, weighted ORDER BY a DESC, first LIMIT 10", GQL, True),
    ("BQ4", "MATCH (a:Person)-[k:KNOWS]-(b:Person) LET who = a.name RETURN who, sum(a.age + b.age) AS ages, sum(CASE WHEN b.age > 28 THEN 1 ELSE 0 END) AS older, count(DISTINCT CASE WHEN k.since > 2011 THEN b.name END) AS late GROUP BY who", GQL, False),
    ("BQ5", "MATCH (p:Person) WITH p, p.age > 28 AS older, p.w IS NOT NULL AS weighted RETURN older, weighted, count(*) AS n, avg(p.age) AS a, sum(p.age * 2) AS twice, sum(CASE WHEN p.name < 'K' THEN 1 ELSE 0 END) AS early", BOTH, False),
    ("BQ6", "MATCH (a:Person)-[k:KNOWS]->(b:Person) WITH a.name AS who, b, k RETURN who, count(*) AS n, avg(b.age) AS age, max(k.since) AS last, count(DISTINCT CASE WHEN b.w IS NULL THEN b.name END) AS unweighted", BOTH, False),
]:
    case(case_id, query, languages, "social", is_ordered)

# BR: a statement that ends with a write and no RETURN has no result, no columns and no rows
#     (#580; ISO GQL's omitted result). A GQL statement of one INSERT or CREATE returned the
#     last node it created (BR1 to BR3), also after NEXT (BR4). A lone INSERT after NEXT
#     reads the rows the statement before returns (BR5: it created a new node `w`), and
#     one empty row after a statement without a result (BR7: it wrote nothing). A DELETE
#     of a variable nothing binds fails (BR9: it deleted every node). These cases write,
#     in order, on a database of their own (fixture `writes`); BR6, BR8 and BR10 read what
#     they wrote.
for case_id, query, languages in [
    ("BR1", "CREATE (:W {k: 3})", BOTH),
    ("BR2", "INSERT (:W {k: 19})-[:R]->(:W {k: 88})", GQL),
    ("BR3", "INSERT (:W {k: 3}), (:W {k: 19})", GQL),
    ("BR4", "INSERT (:W {k: 88}) NEXT INSERT (:W {k: 3})", GQL),
    ("BR5", "MATCH (w:W {k: 88}) RETURN w NEXT INSERT (w)-[:R]->(:V {k: 19})", GQL),
    ("BR6", "MATCH (n) OPTIONAL MATCH (n)-[:R]->(m) RETURN labels(n) AS l, n.k AS k, m.k AS to", BOTH),
    ("BR7", "MATCH (w:W {k: 3}) SET w.k = 3 NEXT INSERT (:U {k: 88})", GQL),
    ("BR8", "MATCH (u:U) RETURN count(u) AS n", BOTH),
    ("BR9", "DETACH DELETE w", GQL),
    ("BR10", "MATCH (n) RETURN count(n) AS n", BOTH),
]:
    case(case_id, query, languages, "writes")

# BS: a mistake in the query text is a semantic error that names it (#588), never an
#     internal error: an unknown procedure (BS1), an unknown YIELD column (BS2), a
#     function called with no argument (BS3), a Cypher DELETE of a variable nothing
#     binds (BS4, which said only "DELETE requires input"; a write, so on the `writes`
#     fixture after the BR cases).
for case_id, query, languages in [
    ("BS1", "CALL grafeo.vincent()", BOTH),
    ("BS2", "CALL grafeo.procedures() YIELD mia", GQL),
    ("BS3", "MATCH (p:Person)-[r]->(q) RETURN type()", BOTH),
]:
    case(case_id, query, languages)
case("BS4", "DELETE w", CYPHER, "writes")

# BT: a GQL GROUP BY names an alias of the RETURN list, as Microsoft Fabric documents it
#     (it was an undefined variable): a computed key (BT1), an alias and an expression at
#     once in the shape of Fabric's example (BT2), an alias key after an aggregate item,
#     with ORDER BY (BT3), the alias of a node (BT4). A RETURN item that is neither a
#     grouping key nor an aggregate says so (BT5; it was "Undefined variable 'p.name'").
#     A RETURN item over a grouped node or key is computed per group (BT6, BT7; they were
#     undefined variables), and one that reads another variable of the grouped rows
#     beside an aggregate says so (BT8; it was null in every group)
for case_id, query, is_ordered in [
    ("BT1", "MATCH (p:Person) RETURN p.age % 2 AS odd, count(*) AS n GROUP BY odd", False),
    ("BT2", "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN c.w AS cityW, c.name, count(*) AS population, avg(p.age) AS average_age GROUP BY cityW, c.name", False),
    ("BT3", "MATCH (a:Person)-[k:KNOWS]-(b:Person) RETURN count(*) AS n, a.name AS who, max(k.since) AS last GROUP BY who ORDER BY who", True),
    ("BT4", "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN b AS friend, count(*) AS n GROUP BY friend", False),
    ("BT5", "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN p.name AS name, count(*) AS n GROUP BY c", False),
    ("BT6", "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN c.name AS city, count(*) AS n GROUP BY c", False),
    ("BT7", "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN upper(a.name) AS who, count(*) * 100 + a.age AS code GROUP BY a", False),
    ("BT8", "MATCH (p:Person) RETURN p.name AS name, count(*) + p.age AS n GROUP BY p.name", False),
]:
    case(case_id, query, GQL, "social", is_ordered)

# BU: CREATE GRAPH ... AS COPY OF copies the source's nodes, edges, labels and properties
#     (#423; it created an empty graph), on the `writes` fixture after the BS cases: the
#     copy holds both people and their edge (BU6, BU7), then the session goes back to the
#     default graph for the cases after it (BU8)
for case_id, query in [
    ("BU1", "CREATE GRAPH copy_src"),
    ("BU2", "USE GRAPH copy_src"),
    ("BU3", "INSERT (:Person {name: 'Mia', w: 106})-[:KNOWS {since: 2019, w: 6}]->(:Person {name: 'Butch', w: 107})"),
    ("BU4", "CREATE GRAPH copy_dst AS COPY OF copy_src"),
    ("BU5", "USE GRAPH copy_dst"),
    ("BU6", "MATCH (p:Person) RETURN p.name, p.w"),
    ("BU7", "MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.name, b.name, k.since, k.w"),
    ("BU8", "USE GRAPH default"),
]:
    case(case_id, query, GQL, "writes")

# BV: GQL number literals (#610). A number with a point is an exact decimal, one with an
#     exponent or the suffix F or D a float, and the suffix M makes any number a decimal
#     (BV1 to BV4); a decimal with an integer is a decimal, with a float a float, and
#     division gives 16 digits (BV5, BV6); ceil keeps a decimal, sqrt gives a float (BV7);
#     a decimal equals an integer and a numeric string of its value (BV8, BV9), also in a
#     filter on a property (BV10); a decimal division by zero is null, a float one an
#     infinity (BV11)
for case_id, query in [
    ("BV1", "RETURN 0.1 + 0.2 = 0.3 AS exact, 0.1e0 + 0.2e0 = 0.3e0 AS approximate"),
    ("BV2", "RETURN 1.50 AS d, 1.5e0 AS f"),
    ("BV3", "RETURN 2M AS m, 2.5F AS f, 2.5D AS d, 2.50m AS lower"),
    ("BV4", "RETURN -0.25 AS d, 0.0 AS zero"),
    ("BV5", "RETURN 1.5 + 1 AS di, 1.5 + 1.0e0 AS df, 1.25 * 4 AS product"),
    ("BV6", "RETURN 1 / 3.0 AS third, 2.0 / 4 AS half"),
    ("BV7", "RETURN ceil(2.3) AS c, floor(-2.3) AS f, round(2.5) AS r, sqrt(2.25) AS s"),
    ("BV8", "RETURN 3.0 = 3 AS i, 1.5 = 1.5e0 AS f, 3.0 < 4 AS lt"),
    ("BV9", "RETURN '5' = 5.0 AS s, '5.00' = 5.0 AS scale, 'five' = 5.0 AS word"),
    ("BV10", "MATCH (p:Person) WHERE p.age = 30.0 RETURN p.name"),
    ("BV11", "RETURN 1.0 / 0 AS d, 1.0e0 / 0.0e0 AS f"),
]:
    case(case_id, query, GQL)

# BW: decimals by function and cast (#610). toDecimal makes a decimal of a number or a
#     numeric string in GQL and Cypher, and with a precision and scale rounds or gives
#     null (BW1, BW2); a GQL CAST to DECIMAL or DEC keeps the scale, to DECIMAL(p, s)
#     rounds, to LIST<DECIMAL> converts each item (BW3 to BW5)
for case_id, query, languages in [
    ("BW1", "RETURN toDecimal(1.5e0) AS f, toDecimal('2.50') AS s, toDecimal(3) AS i, toDecimal('x') AS n", BOTH),
    ("BW2", "RETURN toDecimal(1.005e0, 5, 2) AS r, toDecimal(1234.5e0, 5, 2) AS o", BOTH),
    ("BW3", "RETURN CAST('1.50' AS DECIMAL) AS d, CAST(1.5e0 AS DEC) AS f", GQL),
    ("BW4", "RETURN CAST(2.345 AS DECIMAL(10, 2)) AS r, CAST(123.4 AS DECIMAL(4, 2)) AS o", GQL),
    ("BW5", "RETURN CAST([1, '2.5', 0.5e0] AS LIST<DECIMAL>) AS l", GQL),
]:
    case(case_id, query, languages)

# BX: equal text search scores rank by ascending node id, so a cut at k inside a tie keeps
#     the lowest id (#619; hash order decided it): 'graph database' (Amsterdam) and 'graph
#     theory' (Paris) score the same for 'graph'
ordered("BX1", "CALL grafeo.search.text('Doc', 'body', 'graph', 1) YIELD node_id RETURN node_id", BOTH, "search")
ordered("BX2", "CALL grafeo.search.text('Doc', 'body', 'graph', 2) YIELD node_id RETURN node_id", BOTH, "search")

# BY: numeric errors (#639). An integer result that does not fit fails the query (22003),
#     an integer or decimal division by zero too (22012), in a RETURN and a WHERE (BY1 to
#     BY4); a float division keeps its IEEE result and a null operand gives null (BY5); a
#     false left side decides an AND, so a guard before the division keeps its rows out (BY6);
#     an integer sum fails only when its final value does not fit (BY7, BY8)
for case_id, query, languages in [
    ("BY1", "RETURN 9223372036854775807 + 1 AS x", BOTH),
    ("BY2", "RETURN 1 % 0 AS x", BOTH),
    ("BY3", "MATCH (p:Person) RETURN p.name, 100 / (p.age - p.age) AS x", BOTH),
    ("BY4", "MATCH (p:Person) WHERE 100 / (p.age - 30) > 1 RETURN p.name", BOTH),
    ("BY5", "RETURN toFloat(1) / 0 AS f, null / 0 AS n, -9223372036854775807 - 1 AS m", BOTH),
    ("BY6", "MATCH (p:Person) WHERE p.age <> 30 AND 100 / (p.age - 30) > 1 RETURN p.name", BOTH),
    ("BY7", "UNWIND [9223372036854775807, 1] AS x RETURN sum(x) AS s", BOTH),
    ("BY8", "UNWIND [9223372036854775807, 1, -1] AS x RETURN sum(x) AS s", BOTH),
]:
    case(case_id, query, languages)

# BZ: a stored procedure's arguments are values bound to its parameters, as a statement's
#     parameters are: a parameter that prefixes another keeps its value (BZ1), a value with
#     a quote and query text stays a value and runs nothing (BZ2, then BZ3 counts the
#     nodes), a float, a list and a map arrive as themselves, not as text (BZ4)
for case_id, query in [
    ("BZ1", "CALL pair('Alix', 'Gus', 'Mia') YIELD a, ab, abc RETURN a, ab, abc"),
    ("BZ2", r"CALL same('it\'s\' AS v NEXT MATCH (n) DETACH DELETE n RETURN 1') YIELD v RETURN v"),
    ("BZ3", "MATCH (p:Person) RETURN count(p) AS c"),
    ("BZ4", "CALL same([2.5e0, [3, 'Berlin'], {city: 'Prague'}]) YIELD v RETURN v"),
]:
    case(case_id, query, GQL, "procedures")

# CA: a procedure call inside a query runs once per incoming row, whose variables stay in
#     scope: five people times two labels (CA1), each UNWIND value with each label (CA2), a
#     row's own value beside the call's (CA3), a WHERE after YIELD (CA4); Cypher dropped the
#     input and GQL did not parse a CALL ... YIELD followed by RETURN inside a query
for case_id, query in [
    ("CA1", "MATCH (p:Person) CALL db.labels() YIELD label RETURN count(*) AS c"),
    ("CA2", "UNWIND [1, 2] AS x CALL db.labels() YIELD label RETURN x, label"),
    ("CA3", "MATCH (a:Person {name: 'Alix'}) CALL db.labels() YIELD label RETURN a.name AS a, label"),
    ("CA4", "MATCH (p:Person) CALL db.labels() YIELD label WHERE label = 'City' RETURN p.name AS name, label"),
]:
    case(case_id, query)

# CB: an undirected pattern takes a self-loop once (openCypher TCK Match3 [11], [12]): the
#     loop alone (CB1), every edge from both ends and the loop from its one end (CB2), a
#     one-hop variable-length walk (CB3), a COUNT subquery (CB4); and the names the engine
#     makes up skip the user's: an aggregate column (CB5), an anonymous edge's column (CB6)
for case_id, query in [
    ("CB1", "MATCH (n)-[r]-(n) RETURN n.name AS name"),
    ("CB2", "MATCH (a)-[r]-(b) RETURN count(r) AS c"),
    ("CB3", "MATCH (m:Person {name: 'Mia'})-[*1..1]-(x) RETURN x.name AS name"),
    ("CB4", "MATCH (m:Person {name: 'Mia'}) RETURN COUNT { MATCH (m)-[]-(m) } AS c"),
    ("CB5", "UNWIND [3, 19] AS _agg_0 RETURN _agg_0, count(*) > 0 AS any"),
    ("CB6", "MATCH (_anon_edge_0:Person {name: 'Gus'}), (a)-[]->(b) RETURN _anon_edge_0.name AS n, count(*) AS c"),
]:
    case(case_id, query, BOTH, "loops")

# CC: MERGE matches the whole pattern or creates all of it (openCypher), in GQL and Cypher:
#     a pattern of two relationships is created, then found (CC1 to CC3, refused before), a
#     node the pattern does not connect is not reused (CC5, CC6: a second Gus), and a node
#     MERGE's SET n = {...} replaces the properties (CC7). Cypher reads arrows both ways as
#     either direction (CC8), refuses CREATE without a type (CC9), and binds IN tighter than
#     = (CC10). A MERGE of a lone node bound before is refused (CC11; it matched every node).
#     An ON MATCH or ON CREATE item reads the merged node's own property (CC12, CC13; it
#     wrote null).
#     The cases write, in order, on a database of their own (fixture `merges`).
for case_id, query, languages in [
    ("CC1", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) MERGE (a)-[:S]->(b)-[:T]->(n:N {id: 3}) RETURN n.id AS id", CYPHER),
    ("CC2", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) MERGE (a)-[:S]->(b)-[:T]->(n:N {id: 3}) RETURN n.id AS id", CYPHER),
    ("CC3", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) MERGE (a)-[:S2]->(b)-[:T2]->(n:N2 {id: 3}) RETURN n.id AS id", GQL),
    ("CC4", "MATCH (n) RETURN count(n) AS c", BOTH),
    ("CC5", "MATCH (v:Person {name: 'Vincent'}) MERGE (v)-[:KNOWS]->(g:Person {name: 'Gus'}) RETURN count(g) AS c", CYPHER),
    ("CC6", "MATCH (p:Person {name: 'Gus'}) RETURN count(p) AS c", BOTH),
    ("CC7", "MERGE (n:X {id: 1}) ON CREATE SET n = {fresh: 2} RETURN n.id AS id, n.fresh AS fresh", CYPHER),
    ("CC8", "MATCH (g:Person {name: 'Gus'})<-[:KNOWS]->(b) RETURN b.name AS b", CYPHER),
    ("CC9", "CREATE (a)-[]->(b)", CYPHER),
    ("CC10", "RETURN 1 = 2 IN [false] AS v", CYPHER),
    ("CC11", "MERGE (m) MERGE (m) RETURN count(*) AS c", BOTH),
    ("CC12", "MERGE (a:Person {name: 'Alix'}) ON MATCH SET a.seen = a.name RETURN a.seen AS s", BOTH),
    ("CC13", "UNWIND [1] AS i MERGE (n:Y {id: 4}) ON CREATE SET n.copy = n.id RETURN n.copy AS c", BOTH),
]:
    case(case_id, query, languages, "merges")

# CD: a condition on a variable-length edge holds for each edge (Cypher read its inline WHERE
#     against the edge list and returned nothing; GQL already checked each edge): alone
#     (CD1), reading the row (CD2), with the edge list after the pattern (CD3); a pattern
#     from a node an OPTIONAL MATCH did not find matches nothing (CD4, an internal error);
#     collect_list is collect under its ISO GQL name (CD5)
for case_id, query, languages in [
    ("CD1", "MATCH (a:P {i: 0})-[e:KNOWS*1..3 WHERE e.w > 10]->(b) RETURN b.i AS i", BOTH),
    ("CD2", "UNWIND [15, 25] AS t MATCH (a:P {i: 0})-[e:KNOWS*1..3 WHERE e.w > t]->(b) RETURN t, b.i AS i", BOTH),
    ("CD3", "MATCH (a:P {i: 0})-[e:KNOWS*1..3 WHERE e.w > 10]->(b) RETURN size(e) AS hops", BOTH),
    ("CD4", "OPTIONAL MATCH (n:Missing) MATCH (n)-[:KNOWS*1..3]->(m) RETURN count(m) AS c", BOTH),
    ("CD5", "UNWIND [3, 19] AS x RETURN collect_list(x) AS l", GQL),
]:
    case(case_id, query, languages, "weighted")

# CE: aggregate calls. An aggregate takes its number of arguments (CE1 counted the first,
#     CE2 counted the rows); a COUNT subquery in an aggregate's argument or as a grouping key
#     runs per row (CE3, CE4, internal errors); GQL takes HAVING before ORDER BY (CE5, a
#     syntax error). Without GROUP BY an item with an aggregate reads only the keys (the
#     items without one): another variable is refused (CE6, openCypher's
#     AmbiguousAggregationExpression), and a key, also in CASE, or a CALL import reads its
#     value (CE7 to CE9; all four returned null)
for case_id, query, languages in [
    ("CE1", "MATCH (p:P) RETURN count(p.i, p.i) AS c", BOTH),
    ("CE2", "MATCH (p:P) RETURN sum() AS s", BOTH),
    ("CE3", "UNWIND [1, 2] AS j RETURN sum(COUNT { MATCH (t:P) WHERE t.i = 3 - j }) AS s", BOTH),
    ("CE4", "UNWIND [1, 2, 3] AS j RETURN COUNT { MATCH (t:P) WHERE t.i = 2 * j } AS found, count(*) AS c", BOTH),
    ("CE5", "MATCH (p:P) RETURN p.i % 2 AS odd GROUP BY odd HAVING count(*) > 1 ORDER BY odd", GQL),
    ("CE6", "MATCH (p:P) RETURN p.i % 2 AS odd, count(*) + p.i AS n", BOTH),
    ("CE7", "MATCH (p:P) RETURN p.i AS i, count(*) + p.i AS n", BOTH),
    ("CE8", "UNWIND [100] AS t CALL (t) { MATCH (p:P) RETURN count(*) + t AS n } RETURN n", BOTH),
    ("CE9", "MATCH (p:P) RETURN p.i AS i, CASE WHEN count(*) > 1 THEN -1 ELSE p.i END AS c", BOTH),
]:
    case(case_id, query, languages, "weighted")

# CF: id, elementId and properties read the node or edge any expression yields, as labels
#     does (CF1 to CF3, null before), and properties of a map is the map (CF4, null);
#     datetime, date and time read a zoned datetime: its instant, and its local date and time
#     of day with the offset (CF5, null). A label added to a node converts its values to the
#     label's types (CF6, CF7: "expects Float64" before)
for case_id, query, languages, fixture in [
    ("CF1", "MATCH (n:P {i: 0}) WITH n, [n] AS l RETURN properties(l[0]) AS p, id(l[0]) = id(n) AS same", BOTH, "weighted"),
    ("CF2", "MATCH (a:P {i: 0})-[r]->() WITH r, [r] AS l RETURN properties(l[0]) AS p, elementId(l[0]) = elementId(r) AS same", BOTH, "weighted"),
    ("CF3", "MATCH (a:P {i: 0})-[r]->() RETURN properties(startNode(r)) AS p", BOTH, "weighted"),
    ("CF4", "RETURN properties({a: 1}) AS p", BOTH, "weighted"),
    ("CF5", "RETURN date(zoned_datetime('2024-03-01T00:30:00+01:00')) AS d, time(zoned_datetime('2024-03-01T00:30:00+01:00')) AS t, datetime(zoned_datetime('2024-03-01T00:30:00+01:00')) AS i", BOTH, "weighted"),
    ("CF6", "MATCH (n:Lead {id: 1}) SET n:Customer RETURN n.spend AS s", GQL, "leads"),
    ("CF7", "MATCH (n:Lead {id: 2}) SET n:Customer RETURN n.spend AS s", CYPHER, "leads"),
]:
    case(case_id, query, languages, fixture)

# CG: ORDER BY scope in GQL, as Cypher has it since 0.6.0-beta.1 (openCypher): after a plain
#     WITH it reads the WITH's input (CG1, GQL: "Undefined variable"); after an aggregating
#     RETURN a key that repeats an aggregate or a grouping key reads its column (CG2, CG3, GQL:
#     refused and an internal error), and a dropped variable is "Undefined variable" (CG4,
#     GQL: an internal error), also after a DISTINCT WITH (CG5). Every GQL ORDER BY puts nulls
#     last (#571), also the ORDER BY statement (CG6, CG7: nulls first descending). With
#     DISTINCT, ORDER BY reads only what the clause returns (CG8, it returned duplicates),
#     an unaliased returned expression too (CG9)
for case_id, query, languages in [
    ("CG1", "MATCH (a:Person) WITH a.name AS name ORDER BY a.age RETURN name", BOTH),
    ("CG2", "MATCH (a:Person)-[:LIVES_IN]->(c) RETURN c.name, max(a.age) ORDER BY max(a.age)", BOTH),
    ("CG3", "MATCH (a:Person) RETURN a.name AS name, count(*) AS c ORDER BY a.name DESC", BOTH),
    ("CG6", "MATCH (a:Person) WITH a.w AS w ORDER BY w DESC RETURN w", GQL),
    ("CG7", "MATCH (a:Person) ORDER BY a.w DESC RETURN a.w AS w", GQL),
    ("CG9", "MATCH (a:Person) RETURN DISTINCT a.age > 29 ORDER BY a.age > 29", BOTH),
]:
    ordered(case_id, query, languages, "social")
for case_id, query in [
    ("CG4", "MATCH (a:Person) RETURN count(*) AS c ORDER BY a.age"),
    ("CG5", "MATCH (a:Person) WITH DISTINCT a.age > 29 AS old ORDER BY a.name RETURN old"),
    ("CG8", "MATCH (a:Person) RETURN DISTINCT a.age > 29 AS old ORDER BY a.name"),
]:
    case(case_id, query, BOTH, "social")

# CH: IS TYPED DECIMAL holds for a decimal (#610): a literal, the result of arithmetic and a
#     list of decimals (it was false outside a LIST<...> type)
for case_id, query in [
    ("CH1", "RETURN 1.50 IS TYPED DECIMAL AS d, 1.50 IS TYPED DEC AS dec, 1.50 IS TYPED FLOAT64 AS f"),
    ("CH2", "RETURN (1.50 + 1) IS TYPED DECIMAL AS d, toDecimal(2) IS TYPED DECIMAL AS t"),
    ("CH3", "RETURN [1.5, 2.25] IS TYPED LIST<DECIMAL> AS l, 1.5e0 IS TYPED DECIMAL AS f"),
]:
    case(case_id, query, GQL, "empty")

# CI: abs of the smallest integer fails as out of range (22003, #639), as its negation does;
#     abs of other integers is unchanged
for case_id, query in [
    ("CI1", "UNWIND [-9223372036854775807 - 1] AS x RETURN abs(x) AS a"),
    ("CI2", "UNWIND [-9223372036854775807, -3, 0] AS x RETURN abs(x) AS a"),
]:
    case(case_id, query, BOTH, "empty")

# CJ: float = and <> are exact (IEEE 754): a float sum is not its rounded value (CJ1, CJ2), -0.0
#     equals 0.0 and NaN equals nothing (CJ3), a value near 0 or just below 1 is not 0 or 1
#     (CJ4), an integer equals only a float of exactly its value (CJ5), DISTINCT keeps NaN
#     together (CJ6)
for case_id, query, languages in [
    ("CJ1", "RETURN 0.1e0 + 0.2e0 = 0.3e0 AS eq, 0.1e0 + 0.2e0 <> 0.3e0 AS ne", GQL),
    ("CJ2", "RETURN 0.1 + 0.2 = 0.3 AS eq, 0.1 + 0.2 <> 0.3 AS ne", CYPHER),
    ("CJ3", "RETURN -0.0e0 = 0.0e0 AS z, NaN = NaN AS nan, NaN <> NaN AS ne", GQL),
    ("CJ4", "RETURN 1.0e-300 = 0 AS tiny, 0.9999999999999999e0 = 1 AS one", GQL),
    ("CJ5", "RETURN 9007199254740993 = 9007199254740992.0e0 AS above, 9007199254740992 = 9007199254740992.0e0 AS exact", GQL),
    ("CJ6", "UNWIND [NaN, NaN, 0.0e0, -0.0e0] AS x RETURN count(DISTINCT x) AS n", GQL),
]:
    case(case_id, query, languages, "empty")

# CK: GQL names in backticks and doubled quotes. SET and REMOVE take the name inside the
#     backticks (CK1 to CK3: the key and label kept their backticks, so REMOVE missed the
#     real ones), and a doubled backtick is one (CK4). In a string literal a doubled quote is
#     the quote (CK5, CK6: syntax errors; ISO GQL 21.2). The cases write, in order, on a
#     database of their own (fixture `quoted`)
for case_id, query in [
    ("CK1", "MATCH (n:Person) SET n.`two words` = 2 RETURN n.`two words` AS v, keys(n) AS k"),
    ("CK2", "MATCH (n:Person) SET n:`Odd Label` RETURN labels(n) AS l"),
    ("CK3", "MATCH (n:Person) REMOVE n.`two words`, n:`Odd Label` RETURN keys(n) AS k, labels(n) AS l"),
    ("CK4", "MATCH (n:Person) SET n.`a``b` = 1 RETURN keys(n) AS k"),
    ("CK5", "RETURN 'O''Brien' AS s, '''' AS one_quote"),
    ("CK6", 'RETURN "say ""hi""" AS s'),
]:
    case(case_id, query, GQL, "quoted")

# CL: <, <=, > and >= compare an integer with a float exactly, as ORDER BY and = do: an integer
#     above 2^53 against its nearest float (CL1, CL2), a filter over stored values (CL3), NaN
#     is neither less nor greater than a number (CL4)
for case_id, query in [
    ("CL1", "RETURN 9007199254740993 > 9007199254740992.0e0 AS gt, 9007199254740993 <= 9007199254740992.0e0 AS le"),
    ("CL2", "RETURN 9007199254740992.0e0 < 9007199254740993 AS lt, 9007199254740992 >= 9007199254740992.0e0 AS ge"),
    ("CL3", "UNWIND [9007199254740992, 9007199254740993, 9007199254740994] AS v WITH v WHERE v > 9007199254740992.0e0 RETURN v ORDER BY v"),
    ("CL4", "RETURN NaN < 1 AS lt, NaN > 1 AS gt, 1 >= NaN AS ge, NaN <= NaN AS le"),
]:
    case(case_id, query, GQL, "empty")

# CM: numeric literal forms. A point with digits on one side only is a number (CM1: `.5` in
#     both languages, exact in GQL and a float in Cypher; CM2: `5.` in GQL), `_` between digits is a separator in GQL (CM3; in
#     Cypher it ends the number, CM4), and a float literal past the float range is an error,
#     22003 in GQL and a syntax error in Cypher (CM5), not infinity. A range after an
#     integer stays a range (CM6)
for case_id, query, languages in [
    ("CM1", "RETURN .5 = 0.5 AS a, -.25 < 0 AS b, .5e1 AS c", BOTH),
    ("CM2", "RETURN 5. = 5 AS same, 5.e1 AS f, [5.,6.][1] AS second", GQL),
    ("CM3", "RETURN 1_000 AS a, 0x7F_FF AS b, 0b1010_0101 AS c, 1_000.5 AS d", GQL),
    ("CM4", "RETURN 1_000 AS a", CYPHER),
    ("CM5", "RETURN 1e400 AS a", BOTH),
    ("CM6", "RETURN [10, 20, 30][1..2] AS slice", BOTH),
]:
    case(case_id, query, languages, "empty")

# CN: unary plus is the number under it and, like unary minus, null for anything else (CN1:
#     numbers; CN2: a string and a boolean, which it passed through unchanged)
for case_id, query in [
    ("CN1", "RETURN +3 AS a, -(+3) AS b, +(-3) AS c, +2.5e0 AS d"),
    ("CN2", "RETURN +'Alix' AS a, +true AS b, -'Alix' AS c"),
]:
    case(case_id, query, BOTH, "empty")

# CO: IS TYPED. A node is of NODE and ANY, not of INT64 (CO1: it was not NODE and was INT64, its
#     id); an edge of EDGE (CO2: it was not); nested lists and two-word types are read (CO3: a
#     syntax error); an ISO type Grafeo has no values of is not supported (CO4: it was false)
for case_id, query in [
    ("CO1", "MATCH (p:Person {name: 'Alix'}) RETURN p IS TYPED NODE AS node, p IS TYPED INT64 AS int64, p IS TYPED ANY AS any"),
    ("CO2", "MATCH (:Person {name: 'Alix'})-[k:KNOWS]->(:Person {name: 'Gus'}) RETURN k IS TYPED EDGE AS edge"),
    ("CO3", "RETURN [[1]] IS TYPED LIST<LIST<INT64>> AS nested, [1, 'x'] IS TYPED LIST<INT64> AS mixed, zoned_datetime('2024-03-15T10:00:00Z') IS TYPED ZONED DATETIME AS zoned"),
    ("CO4", "RETURN 3 IS TYPED INT32 AS r"),
]:
    case(case_id, query, GQL)

# CP: a property value of another type than its node type declares names the type as DDL spells
#     it and the value as a query writes it (CP1: "expects String, got Int64(3)")
case("CP1", "INSERT (:City {name: 3})", GQL, "typed")

# CQ: SQL/PGQ aggregates inside SELECT expressions and HAVING (ISO/IEC 9075-2): an operator over
#     aggregates (CQ1), an aggregate as a function's argument and a CASE over one (CQ2), per GROUP
#     BY group with a key inside the expression (CQ3), and in HAVING (CQ4); all were errors. A
#     column outside GROUP BY and the aggregates stays an error (CQ5)
for case_id, query in [
    ("CQ1", "SELECT COUNT(*) + 1 AS n, -COUNT(*) AS m, SUM(age) / COUNT(*) AS mean FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.age AS age))"),
    ("CQ2", "SELECT ABS(MIN(age) - MAX(age)) AS spread, CASE WHEN COUNT(*) > 2 THEN 'many' ELSE 'few' END AS size FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.age AS age))"),
    ("CQ3", "SELECT age + COUNT(*) AS v FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.age AS age)) GROUP BY age ORDER BY v"),
    ("CQ4", "SELECT age FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.age AS age)) GROUP BY age HAVING ABS(MIN(age) - 30) = 0"),
    ("CQ5", "SELECT age + COUNT(*) AS v FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name, p.age AS age)) GROUP BY name"),
]:
    case(case_id, query, SQL)

# CR: cosine_distance of one direction is exactly 0 and of opposite ones exactly 2, also for
#     very short vectors, a zero vector is at distance 1 (CR1, CR2), cosine_similarity is 1 and
#     -1 (CR3); HOME_SCHEMA and HOME_GRAPH name a default session's home, 'default' (CR4)
for case_id, query, languages in [
    ("CR1", "RETURN cosine_distance([0.3, -1.7, 2.9], [0.3, -1.7, 2.9]) AS same, cosine_distance([0.3, -1.7, 2.9], [-0.3, 1.7, -2.9]) AS opposite, cosine_distance([1.0e-10, 1.0e-10], [1.0e-10, 1.0e-10]) AS tiny", BOTH),
    ("CR2", "RETURN cosine_distance([1.0, 2.0], [0.0, 0.0]) AS one_zero, cosine_distance([0.0, 0.0], [0.0, 0.0]) AS both_zero", BOTH),
    ("CR3", "RETURN cosine_similarity([0.3, -1.7, 2.9], [0.3, -1.7, 2.9]) AS same, cosine_similarity([0.3, -1.7, 2.9], [-0.3, 1.7, -2.9]) AS opposite", BOTH),
    ("CR4", "RETURN HOME_SCHEMA AS s, HOME_GRAPH AS g, HOME_PROPERTY_GRAPH AS pg", GQL),
]:
    case(case_id, query, languages, "empty")

# CS: Cypher's datetime() is zoned and keeps its offset (CS1), +00:00 without one (CS2); a local
#     datetime's text has no zone (CS3); a zoned datetime plus or minus a duration keeps its offset
#     and two zoned datetimes differ by a duration (CS4); a duration times or divided by a decimal
#     or float carries fractions down (CS5), by zero is 22012 (CS6); normalize gives NFC (CS7);
#     LIKE wildcards match a line break (CS8)
for case_id, query, languages in [
    ("CS1", "WITH datetime('2024-03-15T10:00:00+01:00') AS d RETURN d.hour AS h, d.offset AS o, toString(d + duration('PT1H')) AS later", CYPHER),
    ("CS2", "RETURN toString(datetime('2024-03-15T10:00:00')) AS d, toString(localdatetime('2024-03-15T10:00:00')) AS l", CYPHER),
    ("CS3", "RETURN toString(datetime('2024-03-15T10:00:00')) AS l, CAST(local_datetime('2024-03-15T10:00:00.25') AS STRING) AS c", GQL),
    ("CS4", "RETURN toString(zoned_datetime('2024-03-15T10:00:00+01:00') + DURATION 'PT1H') AS plus, toString(zoned_datetime('2024-01-31T23:30:00+01:00') + DURATION 'P1M') AS month, zoned_datetime('2024-03-15T12:00:00+01:00') - zoned_datetime('2024-03-15T10:00:00Z') = DURATION 'PT1H' AS diff", GQL),
    ("CS5", "RETURN toString(duration('P1D') * 1.5) AS a, toString(duration('P1M') * 1.5) AS b, toString(duration('P1D') / 2) AS c", BOTH),
    ("CS6", "RETURN duration('P1D') / 0 AS r", BOTH),
    ("CS7", "RETURN char_length(normalize('e\u0301')) AS n, normalize('e\u0301') = '\u00e9' AS same", GQL),
    ("CS8", "RETURN 'a\nb' LIKE 'a%' AS percent, 'a\nb' LIKE 'a_b' AS underscore", GQL),
]:
    case(case_id, query, languages, "empty")

# CT: a zoned datetime or time against a local one. GQL reads the local value at the session time
#     zone, UTC without one (CT1 and CT2 hold, as SQL compares them), and Cypher keeps the types
#     apart (CT1 is false and null there, as openCypher defines it): the parity run reports CT1
#     and CT2 on purpose. Two zoned values compare by instant in both (CT3). A named time zone
#     is not a displacement, 22009 (CT4). Cypher's time() is zoned, at +00:00 without an offset,
#     and localtime() local (CT5)
for case_id, query, languages in [
    ("CT1", "RETURN zoned_datetime('2024-03-15T10:00:00+01:00') = local_datetime('2024-03-15T09:00:00') AS eq, zoned_datetime('2024-03-15T10:00:00+01:00') < local_datetime('2024-03-15T11:00:00') AS lt", BOTH),
    ("CT2", "RETURN zonedTime('10:00:00+01:00') = local_time('09:00:00') AS eq", BOTH),
    ("CT3", "RETURN zoned_datetime('2024-03-15T10:00:00+01:00') = zoned_datetime('2024-03-15T09:00:00Z') AS eq", BOTH),
    ("CT5", "RETURN toString(time('10:00:00+01:00')) AS zoned, toString(time('10:00:00')) AS utc, toString(localtime('10:00:00')) AS local", CYPHER),
]:
    case(case_id, query, languages, "empty")
# A session command: on a database of its own (it fails, so it changes nothing)
case("CT4", "SESSION SET TIME ZONE 'Europe/Amsterdam'", GQL, "writes")

# CU: a unary sign takes a number or a duration: on a stored string (CU1), a boolean (CU2) or a
#     list (CU3) it is a type error, 22G03, where it was null; on a duration it negates it (CU4),
#     where it was null; on the smallest integer it is out of range, 22003 (CU5)
for case_id, query, languages, fixture in [
    ("CU1", "MATCH (n:Person {name: 'Alix'}) RETURN -n.name AS a", BOTH, "social"),
    ("CU2", "RETURN +true AS a", BOTH, "empty"),
    ("CU3", "RETURN -[1, 2] AS a", BOTH, "empty"),
    ("CU4", "RETURN toString(-duration('P1DT2H')) AS minus, toString(+duration('PT5M')) AS plus", BOTH, "empty"),
    ("CU5", "RETURN -(-9223372036854775807 - 1) AS a", BOTH, "empty"),
]:
    case(case_id, query, languages, fixture)

# CV: SUM and AVG take numbers or durations: a string among the operands (CV1, a stored one CV2),
#     a numeric string (CV3) and numbers mixed with durations (CV4) are 22G03, where they were
#     skipped or summed as numbers; durations sum and average (CV5), where that was 0
for case_id, query, languages, fixture in [
    ("CV1", "UNWIND [1, 'Alix', 2] AS x RETURN sum(x) AS s", BOTH, "empty"),
    ("CV2", "MATCH (p:Person) RETURN sum(p.name) AS s", BOTH, "social"),
    ("CV3", "UNWIND ['5', '7'] AS x RETURN sum(x) AS s, avg(x) AS a", BOTH, "empty"),
    ("CV4", "UNWIND [duration('P1D'), 3] AS x RETURN sum(x) AS s", BOTH, "empty"),
    ("CV5", "UNWIND [duration('P1D'), duration('PT12H')] AS d RETURN toString(sum(d)) AS s, toString(avg(d)) AS a", BOTH, "empty"),
]:
    case(case_id, query, languages, fixture)

# CW: CAST converts booleans and numbers into each other, 1 and 0 (CW1: to FLOAT64 and DECIMAL,
#     CW2: to BOOLEAN, which was null), as DuckDB does; Cypher's toFloat(true) stays null (CW3)
for case_id, query, languages in [
    ("CW1", "RETURN CAST(true AS FLOAT64) AS f, CAST(false AS DECIMAL) AS d, CAST(true AS INT64) AS i", GQL),
    ("CW2", "RETURN CAST(0 AS BOOLEAN) AS zero, CAST(2 AS BOOLEAN) AS two, CAST(0.0e0 AS BOOLEAN) AS f", GQL),
    ("CW3", "RETURN toFloat(true) AS f, toBoolean(0) AS b", CYPHER),
]:
    case(case_id, query, languages, "empty")

# CX: CAST trims the spaces around a text, as SQL casts a character string (CX1: to numbers, a
#     boolean and a date, which were null), a cast to STRING keeps them (CX2), and Cypher's
#     toInteger does not trim (CX3)
for case_id, query, languages in [
    ("CX1", "RETURN CAST(' 42 ' AS INT64) AS i, CAST(' 1.5 ' AS FLOAT64) AS f, CAST(' true ' AS BOOLEAN) AS b, CAST(' 2024-03-15 ' AS DATE) AS d", GQL),
    ("CX2", "RETURN CAST(' 42 ' AS STRING) AS s", GQL),
    ("CX3", "RETURN toInteger(' 42 ') AS i", CYPHER),
]:
    case(case_id, query, languages, "empty")

# CY: USE g <statement> reads graph g and leaves the session on its graph (grafeo-web#55; it
#     was refused, CY1 to CY3), the same USE may repeat on every UNION operand (CY4); USE
#     CURRENT_GRAPH reads the session's graph (CY5); SELECT ... FROM g reads g (CY6; it read the
#     session's graph); a missing graph is 42002 (CY7); parts on different graphs are not
#     supported yet (CY8)
for case_id, query in [
    ("CY1", "USE floria MATCH (p:Person) RETURN p.name, p.w"),
    ("CY2", "USE GRAPH floria MATCH (a)-[k:KNOWS]->(c) RETURN a.name, c.name, k.since, k.w"),
    ("CY3", "USE floria MATCH (n) RETURN count(n) AS n"),
    ("CY4", "USE floria MATCH (p:Person) RETURN p.name AS name UNION USE floria MATCH (c:City) RETURN c.name AS name"),
    ("CY5", "USE CURRENT_GRAPH MATCH (p:Person) RETURN p.name"),
    ("CY6", "SELECT p.name FROM floria MATCH (p:Person)"),
    ("CY7", "USE nowhere MATCH (n) RETURN n"),
    ("CY8", "USE floria MATCH (p:Person) RETURN p.name AS name UNION MATCH (p:Person) RETURN p.name AS name"),
]:
    case(case_id, query, GQL, "graphs")

# DA: Cypher: a clause after RETURN is an error that names it (DA1 to DA3; the earlier RETURN was
#     dropped and the rest ran), while ORDER BY, SKIP and LIMIT after RETURN belong to it (DA4)
for case_id, query in [
    ("DA1", "RETURN 1 AS a RETURN 2 AS b"),
    ("DA2", "UNWIND [1, 2] AS x RETURN x MATCH (n) RETURN n"),
    ("DA3", "RETURN 1 AS x WITH x RETURN x"),
]:
    case(case_id, query, CYPHER, "empty")
ordered("DA4", "UNWIND [3, 1, 2, 5] AS x RETURN x ORDER BY x SKIP 1 LIMIT 2", CYPHER, "empty")

# CZ: a node or an edge compared with a value of another kind (#180): both languages keep
#     them apart, `=` false and `<>` true with no error (ordering is null in Cypher and fails
#     as not comparable, 22G04, in GQL); a node compared with a node, and ids with ids, are
#     unchanged (CZ4)
for case_id, query in [
    ("CZ1", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN startNode(r) = id(a) AS node_is_id"),
    ("CZ2", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN a = r AS node_is_edge"),
    ("CZ3", "MATCH (p:Person) WHERE p = 0 RETURN p.name AS name"),
    ("CZ4", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) RETURN startNode(r) = a AS same, id(startNode(r)) = id(a) AS ids ORDER BY same"),
]:
    case(case_id, query, BOTH)

# DB: a WITH names each column once (#371; it kept one of two items named alike, DB1 and DB2);
#     Cypher CREATE CONSTRAINT and CREATE INDEX take no name (#344; they failed, DB3 and DB4)
for case_id, query in [
    ("DB1", "MATCH (p:Person) WITH p.name AS x, p.name AS x RETURN x"),
    ("DB2", "MATCH (p:Person)-[:KNOWS]->(q) WITH p, q.name AS p RETURN p"),
]:
    case(case_id, query)
for case_id, query in [
    ("DB3", "CREATE CONSTRAINT FOR (p:Person) REQUIRE p.email IS UNIQUE"),
    ("DB4", "CREATE INDEX FOR (p:Person) ON (p.name)"),
]:
    case(case_id, query, CYPHER, "writes")

# DC: SPARQL terms and operators (#464): results hold exact terms (kind, lexical form,
#     datatype, tag); numbers compare and sort by value, strings as strings, and a string
#     with a number is a type error; EBV, aggregates, GROUP BY, ORDER BY over mixed kinds,
#     ASK and CONSTRUCT. A blank node is tested with isBlank (its label is the store's).
for case_id, query in [
    ("DC1", "SELECT ?s ?o WHERE { ?s ex:name ?o FILTER(isIRI(?s)) }"),
    ("DC2", "SELECT ?s ?a WHERE { ?s ex:age ?a } ORDER BY ?a"),
    ("DC3", "SELECT ?s WHERE { ?s ex:age ?a FILTER(?a > 26) }"),
    ("DC4", "SELECT ?s WHERE { ?s ex:age ?a FILTER(?a > \"26\") }"),
    ("DC5", "SELECT (STR(?a) AS ?t) (DATATYPE(?a) AS ?d) WHERE { ex:gus ex:age ?a }"),
    ("DC6", "SELECT ?n (LANG(?n) AS ?l) WHERE { ex:alix ex:nick ?n } ORDER BY ?l"),
    ("DC7", "SELECT ?s WHERE { ?s ex:nick ?n FILTER(?n = \"Lix\"@fr) }"),
    ("DC8", "SELECT (SUM(?a) AS ?s) (AVG(?a) AS ?avg) (MIN(?a) AS ?lo) (MAX(?a) AS ?hi) WHERE { ?x ex:age ?a }"),
    ("DC9", "SELECT (SUM(?v) AS ?s) WHERE { ?x ex:score ?v }"),
    ("DC10", "SELECT ?x (IF(?v, \"t\", \"f\") AS ?e) WHERE { ?x ex:score ?v } ORDER BY ?x"),
    ("DC11", "SELECT ?o WHERE { ?s ex:city|ex:name|ex:label ?o } ORDER BY ?o"),
    ("DC12", "SELECT ?c (COUNT(?s) AS ?n) WHERE { ?s ex:city ?c } GROUP BY ?c ORDER BY ?c"),
    ("DC13", "SELECT (UCASE(?l) AS ?u) (LANG(UCASE(?l)) AS ?t) WHERE { ex:amsterdam ex:label ?l }"),
    ("DC14", "SELECT ?x WHERE { ?x ex:active ?b FILTER(?b) }"),
    ("DC15", "ASK { ex:alix ex:age 30 }"),
    ("DC16", "CONSTRUCT { ?s ex:aged ?a } WHERE { ?s ex:age ?a }"),
    ("DC17", "SELECT (2.5e0 < 3 AS ?lt) (1/2 AS ?half) (2*1.5 AS ?prod) (1 + 1.0 AS ?sum) WHERE {}"),
    ("DC18", "SELECT ?x WHERE { ?x ex:custom ?c FILTER(?c = \"x\") }"),
    ("DC19", "SELECT (sameTerm(?a, 25) AS ?same) (?a = 25 AS ?eq) WHERE { ex:gus ex:age ?a }"),
    ("DC20", "SELECT (isBlank(?k) AS ?blank) (isIRI(?k) AS ?iri) WHERE { ex:vincent ex:knows ?k }"),
    ("DC21", "SELECT ?d WHERE { ex:alix ex:joined ?d FILTER(?d > \"2019-01-01\"^^xsd:date) }"),
    ("DC22", "SELECT ?code (?code + 0 AS ?n) WHERE { ex:gus ex:code ?code }"),
    ("DC23", "SELECT ?h (?h * 2 AS ?d) WHERE { ex:alix ex:height ?h }"),
    ("DC24", "SELECT (GROUP_CONCAT(?n; SEPARATOR=\",\") AS ?all) WHERE { ex:alix ex:nick ?n }"),
]:
    case(case_id, RDF_PREFIXES + query, SPARQL, "rdf")
ordered("DC25", RDF_PREFIXES + "SELECT ?n WHERE { ?s ex:name ?n } ORDER BY DESC(?n) LIMIT 2 OFFSET 1", SPARQL, "rdf")
# DC26, DC27: a CONSTRUCT orders, groups and cuts its solutions before its template (0.6.4)
ordered("DC26", RDF_PREFIXES + "CONSTRUCT { ?s ex:called ?n } WHERE { ?s ex:name ?n } ORDER BY DESC(?n) LIMIT 2 OFFSET 1", SPARQL, "rdf")
case("DC27", RDF_PREFIXES + "CONSTRUCT { ?s ex:many true } WHERE { ?s ?p ?o } GROUP BY ?s HAVING (COUNT(*) > 3)", SPARQL, "rdf")

# DD: SPARQL writes keep and remove exact terms (#464): a typed literal is removed only by
#     itself (01 and 1 are two terms), a tagged one only with its tag (the reads are
#     unordered: an ORDER BY of mixed literals is what DC tests); a DELETE WHERE whose
#     pattern has no solution deletes nothing, its triples without variables included
#     (DD7 to DD9; 0.6.0 deleted those)
for case_id, query in [
    ("DD1", "INSERT DATA { ex:a ex:v \"01\"^^xsd:integer, \"1\"^^xsd:integer, \"x\"@en, \"x\" }"),
    ("DD2", "SELECT ?v (DATATYPE(?v) AS ?d) WHERE { ex:a ex:v ?v }"),
    ("DD3", "DELETE DATA { ex:a ex:v 1 }"),
    ("DD4", "SELECT ?v WHERE { ex:a ex:v ?v }"),
    ("DD5", "DELETE WHERE { ex:a ex:v \"x\"@en }"),
    ("DD6", "SELECT ?v (LANG(?v) AS ?l) WHERE { ex:a ex:v ?v }"),
    ("DD7", "INSERT DATA { ex:alix ex:nick \"Al\" }"),
    ("DD8", "DELETE WHERE { ex:alix ex:nick \"Al\" . ex:alix ex:age ?a }"),
    ("DD9", "SELECT ?k WHERE { ex:alix ex:nick ?k }"),
]:
    case(case_id, RDF_PREFIXES + query, SPARQL, "rdf_writes")

# DE: graph algorithms read decimal weights, capacities and costs (0.6.0 read them as 1.0,
#     a cost as 0.0): the route through m (DE1), the spanning tree (DE2), the flow (DE3) and
#     its cost (DE4)
for case_id, query in [
    ("DE1", "CALL grafeo.dijkstra({source: 0, weight: 'w'}) YIELD node_id, distance RETURN node_id, distance ORDER BY node_id"),
    ("DE2", "CALL grafeo.kruskal({weight: 'w'}) YIELD source, target, weight RETURN source, target, weight ORDER BY weight"),
    ("DE3", "CALL grafeo.max_flow({source: 0, sink: 2, capacity: 'cap'}) YIELD source, target, flow, max_flow RETURN source, target, flow, max_flow ORDER BY source, target"),
    ("DE4", "CALL grafeo.min_cost_max_flow({source: 0, sink: 2, capacity: 'cap', cost: 'cost'}) YIELD source, target, flow, cost RETURN source, target, flow, cost ORDER BY source, target"),
]:
    ordered(case_id, query, GQL, "decimal_weights")

# DF: an aggregate inside another expression aggregates (#539; 0.6.0 refused it or gave a
#     row per input row): a key read of a collected node (DF1), an index of and a map of a
#     collect (DF2), an aggregate over a LET variable (DF3); a LET variable inside a list,
#     a map and CASE reads its value (DF4)
for case_id, query, languages in [
    ("DF1", "MATCH (p:Person) WITH p ORDER BY p.name RETURN head(collect(p)).name AS first", BOTH),
    ("DF2", "MATCH (p:Person) WITH p ORDER BY p.name RETURN collect(p.name)[0] AS first, {names: collect(p.name)} AS m", BOTH),
    ("DF3", "MATCH (p:Person) RETURN LET x = p.age IN max(x) END AS oldest", GQL),
    ("DF4", "MATCH (p:Person {name: 'Alix'}) RETURN LET x = p.age IN [x, {age: x}, CASE WHEN x > 18 THEN x END] END AS l", GQL),
]:
    case(case_id, query, languages)

# DG: a doubled backtick in a Cypher delimited name is one backtick (DG1, #579; a syntax
#     error in 0.6.0); size and toList of a vector read its elements (DG2, DG3, #585)
for case_id, query, languages in [
    ("DG1", "RETURN 1 AS `a``b`", CYPHER),
    ("DG2", "RETURN size(vector([1.0, 2.0, 3.0])) AS n", BOTH),
    ("DG3", "RETURN toList(vector([0.5, 0.25])) AS l", BOTH),
]:
    case(case_id, query, languages)

# DH: a numeric list written to a vector-indexed property is a VECTOR the index finds (#587;
#     0.6.0 stored a LIST the search left out): a GQL float list (DH1), a SET of integers
#     (DH2), a Cypher CREATE (DH3); a list of another size fails as a vector of that size does
#     (DH4); without an index a list stays a LIST (DH5); the stored types (DH6) and a search
#     that finds all four vectors (DH7)
for case_id, query, languages in [
    ("DH1", "INSERT (:Doc {name: 'Rome', emb: [0.6, 0.8, 0.0]})", GQL),
    ("DH2", "MATCH (d:Doc {name: 'Lisbon'}) SET d.emb = [0, 1, 0]", GQL),
    ("DH3", "CREATE (:Doc {name: 'Vienna', emb: [1, 0, 0]})", CYPHER),
    ("DH4", "INSERT (:Doc {name: 'Oslo', emb: [1.0, 0.0]})", GQL),
    ("DH5", "INSERT (:Draft {name: 'Madrid', emb: [1.0, 0.0]})", GQL),
]:
    case(case_id, query, languages, "list_embeddings")
ordered("DH6", "MATCH (d) WHERE d.emb IS NOT NULL RETURN d.name AS name, d.emb IS TYPED LIST AS list ORDER BY name", GQL, "list_embeddings")
ordered("DH7", "CALL grafeo.search.vector('Doc', 'emb', [0.6, 0.8, 0.0], 10) YIELD node_id RETURN node_id ORDER BY node_id", BOTH, "list_embeddings")

# DI: SQL/PGQ path components (#705): NODES(p) and EDGES(p) hold every node and edge of the
#     walk, in walk order, as COLUMNS (DI1), from a fixed start over one and two hops (DI2),
#     for zero hops (DI3), counted in COLUMNS (DI4) and filtered in the pattern's WHERE (DI5)
for case_id, query in [
    ("DI1", "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {name: 'Jules'})-[p:KNOWS*1..1]->(b:Person) COLUMNS (NODES(p) AS ns, EDGES(p) AS es, LENGTH(p) AS hops))"),
    ("DI2", "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {name: 'Gus'})-[p:KNOWS*1..2]->(b:Person) COLUMNS (NODES(p) AS ns, EDGES(p) AS es, LENGTH(p) AS hops)) ORDER BY hops"),
    ("DI3", "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {name: 'Mia'})-[p:KNOWS*0..0]->(b:Person) COLUMNS (NODES(p) AS ns, EDGES(p) AS es, LENGTH(p) AS hops))"),
    ("DI4", "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {name: 'Alix'})-[p:KNOWS*1..2]->(b:Person) COLUMNS (b.name AS name, CARDINALITY(NODES(p)) AS nodes, CARDINALITY(EDGES(p)) AS edges))"),
    ("DI5", "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {name: 'Alix'})-[p:KNOWS*1..2]->(b:Person) WHERE CARDINALITY(NODES(p)) = 3 COLUMNS (b.name AS name))"),
]:
    case(case_id, query, SQL)

# DJ: a decimal sum is exact in any row order (#669; 0.6.0 failed with 22003 when a running
#     total passed 38 digits, so [a, a, -a] failed where [a, -a, a] did not): the three orders
#     in GQL (DJ1 to DJ3) and Cypher (DJ4 to DJ6); an average of two 38-digit values is
#     that value (DJ7, DJ8), where 0.6.0 failed on their sum
for case_id, query, languages in [
    ("DJ1", "UNWIND [9999999999999999999999999999999999999.0, 9999999999999999999999999999999999999.0, -9999999999999999999999999999999999999.0] AS x RETURN sum(x) AS s", GQL),
    ("DJ2", "UNWIND [9999999999999999999999999999999999999.0, -9999999999999999999999999999999999999.0, 9999999999999999999999999999999999999.0] AS x RETURN sum(x) AS s", GQL),
    ("DJ3", "UNWIND [-9999999999999999999999999999999999999.0, 9999999999999999999999999999999999999.0, 9999999999999999999999999999999999999.0] AS x RETURN sum(x) AS s", GQL),
    ("DJ4", "UNWIND [toDecimal('9999999999999999999999999999999999999.0'), toDecimal('9999999999999999999999999999999999999.0'), toDecimal('-9999999999999999999999999999999999999.0')] AS x RETURN sum(x) AS s", CYPHER),
    ("DJ5", "UNWIND [toDecimal('9999999999999999999999999999999999999.0'), toDecimal('-9999999999999999999999999999999999999.0'), toDecimal('9999999999999999999999999999999999999.0')] AS x RETURN sum(x) AS s", CYPHER),
    ("DJ6", "UNWIND [toDecimal('-9999999999999999999999999999999999999.0'), toDecimal('9999999999999999999999999999999999999.0'), toDecimal('9999999999999999999999999999999999999.0')] AS x RETURN sum(x) AS s", CYPHER),
    ("DJ7", "UNWIND [9999999999999999999999999999999999999.9, 9999999999999999999999999999999999999.9] AS x RETURN avg(x) AS a", GQL),
    ("DJ8", "UNWIND [toDecimal('9999999999999999999999999999999999999.9'), toDecimal('9999999999999999999999999999999999999.9')] AS x RETURN avg(x) AS a", CYPHER),
]:
    case(case_id, query, languages, "empty")

# DK: a WHERE inside a GQL quantified pattern holds per step (#678 item 2; 0.6.0 checked it
#     once over the edge list, and a node condition was an undefined variable): an edge
#     condition (DK1), a node condition (DK2); a two-edge quantified pattern repeats within
#     its bounds (DK3, DK4; 0.6.0 took the segment once); an unbounded walk over a chain
#     (DK5, DK6; 0.6.0 stopped after min + 100 hops; since 0.6.4 GQL refuses an unbounded
#     quantifier without a path mode or a selector with 42001)
for case_id, query, fixture in [
    ("DK1", "MATCH (s:Person {name: 'Alix'})((a)-[e:KNOWS]->(b) WHERE e.w > 1){1,3}(t) RETURN t.name AS t, [x IN e | x.w] AS ws", "social"),
    ("DK2", "MATCH (s:Person {name: 'Alix'})((a)-[e:KNOWS]->(b) WHERE a.age < b.age){1,3}(t) RETURN t.name AS t", "social"),
    ("DK3", "MATCH (s:Person {name: 'Gus'})((a)-[:KNOWS]->(m)-[:KNOWS]->(b)){1,2}(t) RETURN t.name AS t", "social"),
    ("DK4", "MATCH (s:Person {name: 'Gus'})((a)-[:KNOWS]->(m)-[:KNOWS]->(b)){0,1}(t) RETURN t.name AS t", "social"),
    ("DK5", "MATCH (a:N {i: 0})-[:NEXT]->{1,}(b) RETURN count(*) AS n", "chain"),
    ("DK6", "MATCH (a:N {i: 4800})-[*]->(b) RETURN count(*) AS n, max(b.i) AS last", "chain"),
]:
    case(case_id, query, GQL, fixture)

# DL: SPARQL group algebra. A FILTER inside OPTIONAL reads the joined solution (DL1 to DL3,
#     #701; 0.6.0 read the optional pattern alone); a group that opens with MINUS or with
#     an OPTIONAL without a match is one empty solution (DL4 to DL6, #702; 0.6.0 gave the
#     inner pattern); a BIND to a variable in scope is a syntax error (DL7, #703; 0.6.0
#     overwrote it); FILTER EXISTS keeps a row once and binds nothing (DL8), NOT EXISTS
#     without a shared variable removes every row when its pattern matches (DL9, DL10); a
#     variable an OPTIONAL left unbound is compatible with every value of a later pattern
#     (DL6, DL11)
for case_id, query in [
    ("DL1", "SELECT ?n ?c WHERE { ?s ex:name ?n OPTIONAL { ?s ex:city ?c FILTER(!BOUND(?n)) } }"),
    ("DL2", "SELECT ?s ?l WHERE { ?s ex:city ?c OPTIONAL { ?c ex:label ?l FILTER(STRENDS(STR(?s), \"alix\")) } }"),
    ("DL3", "SELECT (COUNT(?c) AS ?k) WHERE { ?s ex:name ?n OPTIONAL { ?s ex:city ?c FILTER(!BOUND(?n)) } }"),
    ("DL4", "SELECT (COUNT(*) AS ?c) WHERE { MINUS { ?s ex:name ?n } }"),
    ("DL5", "SELECT (COUNT(*) AS ?c) WHERE { OPTIONAL { ?s ex:none ?o } }"),
    ("DL6", "SELECT ?s WHERE { OPTIONAL { ?s ex:none ?o } ?s ex:age 40 }"),
    ("DL7", "SELECT ?s ?n WHERE { ?s ex:name ?n BIND(\"x\" AS ?n) }"),
    ("DL8", "SELECT * WHERE { ?s ex:name ?n FILTER EXISTS { ?s ex:nick ?k } }"),
    ("DL9", "SELECT (COUNT(*) AS ?c) WHERE { ?s ex:name ?n FILTER NOT EXISTS { ?x ex:label ?l } }"),
    ("DL10", "ASK { FILTER NOT EXISTS { ?s ex:name ?n } }"),
    ("DL11", "SELECT ?n ?c WHERE { ?s ex:name ?n OPTIONAL { ?s ex:city ?c } ?c ex:label ?l }"),
]:
    case(case_id, RDF_PREFIXES + query, SPARQL, "rdf")

# DM: expression results. Cypher sums no values to 0, GQL keeps null (DM1 to DM3); a float
#     remainder by zero is NaN (DM4, DM5); toString spells the infinities Infinity and
#     -Infinity (DM6); toInteger trims text and truncates decimal text (DM7); toInteger of
#     NaN is null (DM8); a fraction of a second takes the sign of its seconds, and a duration
#     of mixed signs writes the sign once (DM9; 0.6.0 read PT-1.5S as -0.5 s)
for case_id, query, languages in [
    ("DM1", "UNWIND [] AS x RETURN sum(x) AS s, count(x) AS c, avg(x) AS a", CYPHER),
    ("DM2", "UNWIND [[1, null], [2, 5], [2, null]] AS r RETURN r[0] AS g, sum(r[1]) AS s ORDER BY g", CYPHER),
    ("DM3", "UNWIND [] AS x RETURN sum(x) AS s, count(x) AS c, avg(x) AS a", GQL),
    ("DM4", "RETURN 1.5e0 % 0 AS a, toFloat(1) % 0 AS b", GQL),
    ("DM5", "RETURN 1.5 % 0 AS a, toFloat(1) % 0.0 AS b", CYPHER),
    ("DM6", "RETURN toString(Infinity) AS a, toString(-Infinity) AS b, toString(NaN) AS c", BOTH),
    ("DM7", "RETURN toInteger(' 42 ') AS a, toInteger('4.2') AS b, toInteger('-4.7') AS c, toFloat(' 1.5 ') AS d, toInteger('x') AS e", BOTH),
    ("DM8", "RETURN toInteger(NaN) AS a", BOTH),
    ("DM9", "RETURN DURATION 'PT-1.5S' AS d, toString(DURATION 'P1MT-1.5S') AS text, DURATION 'P1MT-1.-5S' AS old", GQL),
]:
    case(case_id, query, languages, "empty")

# DN: selector plans (0.6.1, Deriva). An OR of labels scans each label (DN1, DN2); a
#     top-level EXISTS runs once over the distinct values of the variables it shares:
#     several EXISTS sharing n (DN3), one sharing n and m (DN4), NOT EXISTS (DN5), outer rows
#     that repeat n stay once each (DN6), an empty outer (DN7), and a subquery that divides
#     by zero for nodes no outer row holds does not run for them (DN8, DN9; 0.6.0 failed
#     with division by zero); an EXISTS inside an OR waits for its sibling conjuncts (DN10,
#     DN11; 0.6.0 failed with division by zero); a pattern with several labels scans the
#     smallest, also in an EXISTS (DN12, DN13); a label test the scan holds is no filter
#     (DN14), one on another label is that label (DN15); a negative slice bound counts from
#     the end (DN16, DN17; 0.6.0 gave an empty or the whole list)
for case_id, query, languages in [
    ("DN1", "MATCH (n:Graph) WHERE n:Method OR n:File RETURN n.i AS i", BOTH),
    ("DN2", "MATCH (n:Graph) WHERE n.active AND ((n:Method AND NOT EXISTS { MATCH (n)-[:USES]->(m) WHERE m.i > 1003 }) OR (n:File AND EXISTS { MATCH (n)-[:CONTAINS]->() })) RETURN n.i AS i", BOTH),
    ("DN3", "MATCH (n:Method) WHERE n.active AND EXISTS { MATCH (n)-[:R]->(t) WHERE t.i > 1 } AND EXISTS { MATCH (n)-[:USES]->() } RETURN n.i AS i", BOTH),
    ("DN4", "MATCH (n:Method)-[:USES]->(m:Method) WHERE EXISTS { MATCH (m)-[:USES]->(n) } RETURN n.i AS a, m.i AS b", BOTH),
    ("DN5", "MATCH (n:Method) WHERE NOT EXISTS { MATCH (n)-[:USES]->(m) WHERE m.i > 1003 } RETURN n.i AS i", BOTH),
    ("DN6", "MATCH (n:Method)-[:CALLS]->(c) WHERE EXISTS { MATCH (n)<-[:USES]-() } RETURN n.i AS i, c.k AS k", BOTH),
    ("DN7", "MATCH (n:Method) WHERE n.i > 5000 AND EXISTS { MATCH (m:Graph) WHERE 10 / m.zero > n.i } RETURN count(n) AS c", BOTH),
    ("DN8", "MATCH (n:Method) WHERE n.active AND EXISTS { MATCH (n)-[:R]->(t) WHERE 10 / n.zero > 0 } RETURN count(n) AS c", BOTH),
    ("DN9", "MATCH (n:Method)-[:CALLS]->(c) WHERE n.active AND EXISTS { MATCH (t:Target) WHERE t.i = n.i - 1000 AND 10 / n.zero > 0 } RETURN count(*) AS c", BOTH),
    ("DN10", "MATCH (n:Graph) WHERE n.active AND ((n:Method AND EXISTS { MATCH (n)-[:CALLS|CONTAINS]->(c) WHERE 10 / n.zero > 0 }) OR n.zz = 1) RETURN count(n) AS c", BOTH),
    ("DN11", "MATCH (n:Graph) WHERE ((EXISTS { MATCH (n)-[:CALLS|CONTAINS]->(c) WHERE 10 / n.zero > 0 } AND n:Method) OR n.zz = 1) AND n.active RETURN count(n) AS c", BOTH),
    ("DN12", "MATCH (e:Graph:Method) RETURN e.i AS i", BOTH),
    ("DN13", "MATCH (t:Target) WHERE EXISTS { MATCH (e:Graph:Method)-[:R]->(t) } RETURN t.i AS i", BOTH),
    ("DN14", "MATCH (n:Method) WHERE 'Method' IN labels(n) RETURN count(n) AS c", BOTH),
    ("DN15", "MATCH (n:Graph) WHERE 'File' IN labels(n) RETURN n.i AS i", BOTH),
]:
    case(case_id, query, languages, "codegraph")
for case_id, query in [
    ("DN16", "RETURN [1, 2, 3, 4, 5][-2..] AS a, [1, 2, 3, 4, 5][..-2] AS b, [1, 2, 3, 4, 5][-3..-1] AS c, [1, 2, 3, 4, 5][1..-1] AS d, [1, 2, 3][-10..2] AS e"),
    ("DN17", "UNWIND range(1, 5) AS x WITH collect(x) AS xs RETURN xs[-2..] AS a, xs[..-3] AS b, xs[1..3] AS c"),
]:
    case(case_id, query, BOTH, "empty")
# DN18, DN19: a subquery in an AND chain whose other conjuncts are false is skipped for that row,
#     and the same subquery outside the chain still gives its real value (DN18); a null
#     conjunct does not skip it (DN19)
for case_id, query in [
    ("DN18", "MATCH (n:Method) RETURN n.i AS i, (n.active AND COUNT { MATCH (n)-[:USES]->() } > 0) AS a, COUNT { MATCH (n)-[:USES]->() } AS c"),
    ("DN19", "MATCH (n:Method) WHERE NOT (n.missing = 1 AND EXISTS { MATCH (n)-[:USES]->() }) RETURN n.i AS i"),
]:
    case(case_id, query, BOTH, "codegraph")
# DN20 to DN27: an EXISTS that is not a top-level conjunct runs once over the distinct values
#     it shares (a mark join), with the rows of running it per row: in OR (DN20), NOT EXISTS
#     in OR (DN21), in CASE (DN22), two in one predicate (DN23), beside a top-level EXISTS
#     (DN24), behind a guard on the shared variable that rejects the rows it would divide by
#     zero for (DN25; 0.6.0 failed with division by zero), a shared variable that is null
#     (DN26), and in the WHERE of an OPTIONAL MATCH over the outer variable, which keeps
#     every outer row (DN27; 0.6.0 dropped the rows the WHERE rejects)
for case_id, query in [
    ("DN20", "MATCH (n:Method) WHERE n.i = 1006 OR EXISTS { MATCH (n)-[:USES]->(m) WHERE m.active } RETURN n.i AS i"),
    ("DN21", "MATCH (n:Method) WHERE n.i = 1001 OR NOT EXISTS { MATCH (n)-[:USES]->(m) WHERE m.i > 1002 } RETURN n.i AS i"),
    ("DN22", "MATCH (n:Method) WHERE CASE WHEN EXISTS { MATCH (n)-[:USES]->(m) WHERE m.active } THEN n.i > 1002 ELSE n.i = 1006 END RETURN n.i AS i"),
    ("DN23", "MATCH (n:Method) WHERE EXISTS { MATCH (n)-[:USES]->(m) WHERE m.i > 1003 } OR EXISTS { MATCH (n)<-[:USES]-(m) WHERE m.i = 1005 } RETURN n.i AS i"),
    ("DN24", "MATCH (n:Method) WHERE EXISTS { MATCH (n)-[:R]->(t) WHERE t.i > 1 } AND (n.i = 1006 OR EXISTS { MATCH (n)-[:USES]->(m) WHERE m.active }) RETURN n.i AS i"),
    ("DN25", "MATCH (n:Method) WHERE (n.zero <> 0 AND EXISTS { MATCH (n)-[:USES]->(m) WHERE 10 / n.zero > 0 }) OR n.i = 1006 RETURN n.i AS i"),
    ("DN26", "MATCH (n:Method) OPTIONAL MATCH (n)<-[:USES]-(p) WITH n, p WHERE n.i = 1006 OR EXISTS { MATCH (p)-[:USES]->(m) WHERE m.i > 1003 } RETURN n.i AS i, p.i AS p"),
    ("DN27", "MATCH (n:Method) OPTIONAL MATCH (n)-[:R]->(t) WHERE EXISTS { MATCH (n)-[:USES]->(m) WHERE m.i > 1003 } RETURN n.i AS i, t.i AS t"),
]:
    case(case_id, query, BOTH, "codegraph")

# DO: the wildcard label `%` is "has a label" (ISO/IEC 39075 16.8), so it leaves out a node
#     without one: IS % (DO1; 0.6.0 matched every node), :% (DO2), IS !% and :!% (DO3, DO4);
#     a label expression after `:` that starts with `!` or `(` (DO5 to DO7, syntax errors in
#     0.6.0), and on a node an edge reaches (DO8, DO9); SQL/PGQ the same (DO10 to DO12)
for case_id, query in [
    ("DO1", "MATCH (n IS %) RETURN n.id AS id"),
    ("DO2", "MATCH (n:%) RETURN n.id AS id"),
    ("DO3", "MATCH (n IS !%) RETURN n.id AS id"),
    ("DO4", "MATCH (n:!%) RETURN n.id AS id"),
    ("DO5", "MATCH (n:!Comment) RETURN n.id AS id"),
    ("DO6", "MATCH (n:(Post|Comment)&Message) RETURN n.id AS id"),
    ("DO7", "MATCH (n:!(Post|Comment)) RETURN n.id AS id"),
    ("DO8", "MATCH (:Person)-[]->(m:%) RETURN m.id AS id"),
    ("DO9", "MATCH (:Person)-[]->(m:!%) RETURN m.id AS id"),
]:
    case(case_id, query, GQL, "unlabeled")
for case_id, query in [
    ("DO10", "SELECT id FROM GRAPH_TABLE (MATCH (n IS %) COLUMNS (n.id AS id))"),
    ("DO11", "SELECT id FROM GRAPH_TABLE (MATCH (n:!%) COLUMNS (n.id AS id))"),
    ("DO12", "SELECT id FROM GRAPH_TABLE (MATCH (n:!(Post|Comment)) COLUMNS (n.id AS id))"),
]:
    case(case_id, query, SQL, "unlabeled")

# DP: SQL/PGQ ORDER BY names an alias of the outer SELECT (DP1 to DP4; 0.6.0 failed with an
#     unknown column, or sorted by the COLUMNS column the alias hides, DP3); a parameter named
#     after a reserved word (DP5 to DP7; a syntax error in 0.6.0); LIMIT and OFFSET take a
#     parameter (DP8 to DP10), and a negative, fractional or text one fails as in GQL (DP11 to DP13)
ordered("DP1", "SELECT p.age AS years FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.age AS age)) AS p ORDER BY years", SQL)
ordered("DP2", "SELECT age + 1 AS older FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.age AS age)) ORDER BY older DESC", SQL)
ordered("DP3", "SELECT 100 - age AS age FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.age AS age)) ORDER BY age", SQL)
ordered("DP4", "SELECT name, CARDINALITY(NODES(p)) AS nodes FROM GRAPH_TABLE (MATCH p = (a:Person WHERE a.name = 'Alix')-[:KNOWS]->{1,2}(b:Person) COLUMNS (p AS p, b.name AS name)) ORDER BY nodes DESC, name", SQL)
ordered("DP5", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) WHERE a.age >= $from COLUMNS (a.name AS n)) ORDER BY n", SQL, params={"from": 30})
ordered("DP6", "SELECT n, age + $order AS next FROM GRAPH_TABLE (MATCH (a:Person) WHERE a.age >= $select COLUMNS (a.name AS n, a.age AS age)) ORDER BY next", SQL, params={"order": 1, "select": 30})
case("DP7", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) WHERE a.name = $WHERE OR a.age = $null COLUMNS (a.name AS n))", SQL, params={"WHERE": "Mia", "null": 40})
ordered("DP8", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS n)) ORDER BY n LIMIT $limit", SQL, params={"limit": 2})
ordered("DP9", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS n)) ORDER BY n OFFSET $offset", SQL, params={"offset": 3})
ordered("DP10", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS n)) ORDER BY n LIMIT $n OFFSET $n", SQL, params={"n": 1})
case("DP11", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS n)) LIMIT $limit", SQL, params={"limit": -1})
case("DP12", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS n)) LIMIT $limit", SQL, params={"limit": 1.5})
case("DP13", "SELECT n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS n)) OFFSET $offset", SQL, params={"offset": "two"})

# DQ: OPTIONAL CALL of a named procedure keeps the incoming row, with null in each yielded
#     column, when the procedure gives it no rows (0.6.0 dropped the row like a plain CALL):
#     YIELD WHERE removes every row, per incoming row (DQ1) and as the first clause (DQ2);
#     a procedure with rows gives the same rows as CALL (DQ3); RETURN * lists the declared
#     columns, standalone (DQ4) and after an incoming row (DQ5); an argument from the row is
#     refused, as in CALL (DQ6)
for case_id, query in [
    ("DQ1", "UNWIND [3, 19] AS x OPTIONAL CALL db.labels() YIELD label WHERE label = 'City' RETURN x, label"),
    ("DQ2", "OPTIONAL CALL db.labels() YIELD label WHERE label = 'City' RETURN label"),
    ("DQ3", "UNWIND [3, 19] AS x OPTIONAL CALL db.labels() YIELD label RETURN x, label"),
    ("DQ4", "OPTIONAL CALL same('Alix') RETURN *"),
    ("DQ5", "UNWIND ['Mia'] AS name OPTIONAL CALL pair('Alix', 'Gus', 'Vincent') RETURN *"),
    ("DQ6", "UNWIND ['Alix', 'Gus'] AS name OPTIONAL CALL same(name) YIELD v RETURN name, v"),
]:
    case(case_id, query, GQL, "procedures")

# DR: a filter that can raise goes only to the side of a join that holds the variable's written
#     checks (#714), so it no longer runs on Hans, whom the pattern's label leaves out; 0.6.1
#     copied it to the other side and failed with division by zero: the comma form (DR1), the
#     parts swapped (DR2), labels at the far ends (DR3), written from the far ends (DR5). With
#     checks on both sides (DR4), one chain (DR6), a later MATCH (DR7) or a guard written first
#     (DR8) it never raised. A key of 0 on a node the pattern's label keeps still raises (DR9),
#     also below an expand, on a node with no such edge (DR10)
for case_id, query in [
    ("DR1", "MATCH (a:Person)-[:K]->(b), (a)-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR2", "MATCH (a:Person)-[:L]->(c), (a)-[:K]->(b) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR3", "MATCH (a:Person)-[:K]->(b:City), (a)-[:L]->(c:Town) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR4", "MATCH (a:Person)-[:K]->(b), (a:Big)-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR5", "MATCH (b)<-[:K]-(a:Person), (c)<-[:L]-(a) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR6", "MATCH (b)<-[:K]-(a:Person)-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR7", "MATCH (a:Person)-[:K]->(b) MATCH (a)-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR8", "MATCH (a:Person)-[:K]->(b), (a)-[:L]->(c) WHERE a.k <> 0 AND 100 / a.k > 0 RETURN a.name, b.name, c.name"),
    ("DR9", "MATCH (a:Robot)-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.name, c.name"),
    ("DR10", "MATCH (a:Clerk)-[:K]->(b) WHERE 100 / a.k > 0 RETURN a.name"),
]:
    case(case_id, query, BOTH, "raising")

# DS: a graph type's rules hold only in the graphs bound to it (#730): the default graph keeps what
#     was written, where 0.6.1 filled in Mia (DS1); the bound graph still does (DS2); a write the
#     type would refuse is the default graph's own, where 0.6.1 refused it (DS3, DS4); replacing a
#     graph type that a graph is bound to stays refused (DS5)
case("DS1", "MATCH (p:Person) RETURN p.age, p.name", BOTH, "type_scope")
case("DS2", "USE GRAPH bound MATCH (p:Person) RETURN p.age, p.name", GQL, "type_scope")
case("DS3", "INSERT (:Person {age: 'text'})", GQL, "type_scope")
case("DS4", "MATCH (p:Person) RETURN p.age, p.name", GQL, "type_scope")
case("DS5", "CREATE OR REPLACE GRAPH TYPE t (NODE TYPE Person (age INT64))", GQL, "type_scope")

# DT: a rule over data that breaks it fails and leaves nothing (#729), where 0.6.1 accepted it and
#     enforced it only on later writes: UNIQUE (DT1), NOT NULL (DT2), a node type's required
#     property (DT3) and an edge type's (DT4); rules the data meets are accepted (DT5 to DT7; on
#     0.6.1 DT7 found the type DT4 had left)
for case_id, query in [
    ("DT1", "CREATE CONSTRAINT c1 FOR (n:File) ON (n.id) UNIQUE"),
    ("DT2", "CREATE CONSTRAINT c2 FOR (n:File) ON (n.must) NOT NULL"),
    ("DT3", "CREATE NODE TYPE City (name STRING NOT NULL)"),
    ("DT4", "CREATE EDGE TYPE ROAD (km INTEGER NOT NULL)"),
    ("DT5", "CREATE CONSTRAINT c5 FOR (n:City) ON (n.size) UNIQUE"),
    ("DT6", "CREATE CONSTRAINT c6 FOR (n:City) ON (n.size) NOT NULL"),
    ("DT7", "CREATE EDGE TYPE ROAD (km INTEGER)"),
]:
    case(case_id, query, GQL, "rules_over_data")

# DU: a per-call statement cannot start a transaction that nothing could finish (0.6.1 accepted
#     START TRANSACTION and dropped it), and COMMIT and ROLLBACK keep their 25000
for case_id, query in [
    ("DU1", "START TRANSACTION"),
    ("DU2", "COMMIT"),
    ("DU3", "ROLLBACK"),
]:
    case(case_id, query, GQL, "per_call")

# DV: false is below true (ISO/IEC 39075 19.3): 0.6.1 gave null from an expression (DV1 to DV3), and
#     lost the rows of a filter behind another part of the query (DV5 to DV8), though a filter on a
#     lone scan found them (DV4); null and another type stay null (DV9 to DV11)
for case_id, query in [
    ("DV1", "RETURN false < true AS v"),
    ("DV2", "RETURN true >= true AS v"),
    ("DV3", "RETURN true < false AS v"),
]:
    case(case_id, query, BOTH, "empty")
for case_id, query in [
    ("DV4", "MATCH (n:T) WHERE n.p <= true RETURN n.p"),
    ("DV5", "MATCH (a:A), (n:T) WHERE n.p <= true RETURN n.p"),
    ("DV6", "MATCH (a:A), (n:T) WHERE n.p < true RETURN n.p"),
    ("DV7", "MATCH (a:A), (n:T) WHERE n.p >= true RETURN n.p"),
    ("DV8", "MATCH (a:A), (n:T) WHERE n.p > false RETURN n.p"),
]:
    case(case_id, query, BOTH, "booleans")
for case_id, query in [
    ("DV9", "RETURN true < 1 AS v"),
    ("DV10", "RETURN true < null AS v"),
    ("DV11", "RETURN null <= false AS v"),
]:
    case(case_id, query, BOTH, "empty")

# DW: a label expression holds on the first node of a path, as it does on a lone node and on
#     later nodes; 0.6.1 dropped it there and gave every source with the edge, in GQL and in
#     SQL/PGQ. Plain `:A` and `:A:B`, shortest paths and far ends were right, and stay.
for case_id, query, languages in [
    ("DW1", 'MATCH (x:A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW2", 'MATCH (x:A:B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW3", 'MATCH (x IS A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW4", 'MATCH (x IS A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW5", 'MATCH (x:A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW6", 'MATCH (x:A|B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW7", 'MATCH (x:!A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW8", 'MATCH (x:%)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW9", 'MATCH (x:(A))-[:R]->(t:T) RETURN x.name', GQL),
    ("DW10", 'MATCH (x:Z&A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW11", 'MATCH p = (x:A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW12", 'MATCH p = (x:A:B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW13", 'MATCH p = (x IS A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW14", 'MATCH p = (x IS A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW15", 'MATCH p = (x:A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW16", 'MATCH p = (x:A|B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW17", 'MATCH p = (x:!A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW18", 'MATCH p = (x:%)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW19", 'MATCH p = (x:(A))-[:R]->(t:T) RETURN x.name', GQL),
    ("DW20", 'MATCH p = (x:Z&A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW21", 'MATCH (x:A)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW22", 'MATCH (x:A:B)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW23", 'MATCH (x IS A)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW24", 'MATCH (x IS A&B)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW25", 'MATCH (x:A&B)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW26", 'MATCH (x:A|B)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW27", 'MATCH (x:!A)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW28", 'MATCH (x:%)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW29", 'MATCH (x:(A))-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW30", 'MATCH (x:Z&A)-[:R]->{1,2}(t:T) RETURN x.name', GQL),
    ("DW31", 'MATCH ANY SHORTEST (x:A)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW32", 'MATCH ANY SHORTEST (x:A:B)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW33", 'MATCH ANY SHORTEST (x IS A)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW34", 'MATCH ANY SHORTEST (x IS A&B)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW35", 'MATCH ANY SHORTEST (x:A&B)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW36", 'MATCH ANY SHORTEST (x:A|B)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW37", 'MATCH ANY SHORTEST (x:!A)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW38", 'MATCH ANY SHORTEST (x:%)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW39", 'MATCH ANY SHORTEST (x:(A))-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW40", 'MATCH ANY SHORTEST (x:Z&A)-[:R]->+(t:T) RETURN x.name', GQL),
    ("DW41", 'MATCH (x:A)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW42", 'MATCH (x:A:B)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW43", 'MATCH (x IS A)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW44", 'MATCH (x IS A&B)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW45", 'MATCH (x:A&B)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW46", 'MATCH (x:A|B)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW47", 'MATCH (x:!A)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW48", 'MATCH (x:%)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW49", 'MATCH (x:(A))((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW50", 'MATCH (x:Z&A)((a)-[:R]->(b)){1,1}(t:T) RETURN x.name', GQL),
    ("DW51", 'MATCH (u:T), (x:A)-[:R]->(u) RETURN x.name', GQL),
    ("DW52", 'MATCH (u:T), (x:A:B)-[:R]->(u) RETURN x.name', GQL),
    ("DW53", 'MATCH (u:T), (x IS A)-[:R]->(u) RETURN x.name', GQL),
    ("DW54", 'MATCH (u:T), (x IS A&B)-[:R]->(u) RETURN x.name', GQL),
    ("DW55", 'MATCH (u:T), (x:A&B)-[:R]->(u) RETURN x.name', GQL),
    ("DW56", 'MATCH (u:T), (x:A|B)-[:R]->(u) RETURN x.name', GQL),
    ("DW57", 'MATCH (u:T), (x:!A)-[:R]->(u) RETURN x.name', GQL),
    ("DW58", 'MATCH (u:T), (x:%)-[:R]->(u) RETURN x.name', GQL),
    ("DW59", 'MATCH (u:T), (x:(A))-[:R]->(u) RETURN x.name', GQL),
    ("DW60", 'MATCH (u:T), (x:Z&A)-[:R]->(u) RETURN x.name', GQL),
    ("DW61", 'MATCH (x {k: 1}) MATCH (x:A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW62", 'MATCH (x {k: 1}) MATCH (x:A:B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW63", 'MATCH (x {k: 1}) MATCH (x IS A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW64", 'MATCH (x {k: 1}) MATCH (x IS A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW65", 'MATCH (x {k: 1}) MATCH (x:A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW66", 'MATCH (x {k: 1}) MATCH (x:A|B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW67", 'MATCH (x {k: 1}) MATCH (x:!A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW68", 'MATCH (x {k: 1}) MATCH (x:%)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW69", 'MATCH (x {k: 1}) MATCH (x:(A))-[:R]->(t:T) RETURN x.name', GQL),
    ("DW70", 'MATCH (x {k: 1}) MATCH (x:Z&A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW71", 'OPTIONAL MATCH (x:A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW72", 'OPTIONAL MATCH (x:A:B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW73", 'OPTIONAL MATCH (x IS A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW74", 'OPTIONAL MATCH (x IS A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW75", 'OPTIONAL MATCH (x:A&B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW76", 'OPTIONAL MATCH (x:A|B)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW77", 'OPTIONAL MATCH (x:!A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW78", 'OPTIONAL MATCH (x:%)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW79", 'OPTIONAL MATCH (x:(A))-[:R]->(t:T) RETURN x.name', GQL),
    ("DW80", 'OPTIONAL MATCH (x:Z&A)-[:R]->(t:T) RETURN x.name', GQL),
    ("DW81", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:A)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW82", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:A:B)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW83", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y IS A)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW84", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y IS A&B)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW85", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:A&B)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW86", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:A|B)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW87", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:!A)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW88", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:%)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW89", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:(A))-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW90", 'MATCH (y {k: 1}) WHERE EXISTS { MATCH (y:Z&A)-[:R]->(t:T) } RETURN y.name', GQL),
    ("DW91", 'MATCH (t:T) RETURN COUNT { MATCH (x:A)-[:R]->(t) } AS c', GQL),
    ("DW92", 'MATCH (t:T) RETURN COUNT { MATCH (x:A:B)-[:R]->(t) } AS c', GQL),
    ("DW93", 'MATCH (t:T) RETURN COUNT { MATCH (x IS A)-[:R]->(t) } AS c', GQL),
    ("DW94", 'MATCH (t:T) RETURN COUNT { MATCH (x IS A&B)-[:R]->(t) } AS c', GQL),
    ("DW95", 'MATCH (t:T) RETURN COUNT { MATCH (x:A&B)-[:R]->(t) } AS c', GQL),
    ("DW96", 'MATCH (t:T) RETURN COUNT { MATCH (x:A|B)-[:R]->(t) } AS c', GQL),
    ("DW97", 'MATCH (t:T) RETURN COUNT { MATCH (x:!A)-[:R]->(t) } AS c', GQL),
    ("DW98", 'MATCH (t:T) RETURN COUNT { MATCH (x:%)-[:R]->(t) } AS c', GQL),
    ("DW99", 'MATCH (t:T) RETURN COUNT { MATCH (x:(A))-[:R]->(t) } AS c', GQL),
    ("DW100", 'MATCH (t:T) RETURN COUNT { MATCH (x:Z&A)-[:R]->(t) } AS c', GQL),
    ("DW101", 'CALL { MATCH (x:A)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW102", 'CALL { MATCH (x:A:B)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW103", 'CALL { MATCH (x IS A)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW104", 'CALL { MATCH (x IS A&B)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW105", 'CALL { MATCH (x:A&B)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW106", 'CALL { MATCH (x:A|B)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW107", 'CALL { MATCH (x:!A)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW108", 'CALL { MATCH (x:%)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW109", 'CALL { MATCH (x:(A))-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW110", 'CALL { MATCH (x:Z&A)-[:R]->(t:T) RETURN x.name AS r } RETURN r', GQL),
    ("DW111", 'MATCH (t:T)-[:S]->(x:A) RETURN x.name', GQL),
    ("DW112", 'MATCH (t:T)-[:S]->(x:A:B) RETURN x.name', GQL),
    ("DW113", 'MATCH (t:T)-[:S]->(x IS A) RETURN x.name', GQL),
    ("DW114", 'MATCH (t:T)-[:S]->(x IS A&B) RETURN x.name', GQL),
    ("DW115", 'MATCH (t:T)-[:S]->(x:A&B) RETURN x.name', GQL),
    ("DW116", 'MATCH (t:T)-[:S]->(x:A|B) RETURN x.name', GQL),
    ("DW117", 'MATCH (t:T)-[:S]->(x:!A) RETURN x.name', GQL),
    ("DW118", 'MATCH (t:T)-[:S]->(x:%) RETURN x.name', GQL),
    ("DW119", 'MATCH (t:T)-[:S]->(x:(A)) RETURN x.name', GQL),
    ("DW120", 'MATCH (t:T)-[:S]->(x:Z&A) RETURN x.name', GQL),
    ("DW121", 'SELECT r FROM GRAPH_TABLE (MATCH (x:A)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW122", 'SELECT r FROM GRAPH_TABLE (MATCH (x:A:B)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW123", 'SELECT r FROM GRAPH_TABLE (MATCH (x IS A)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW124", 'SELECT r FROM GRAPH_TABLE (MATCH (x IS A&B)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW125", 'SELECT r FROM GRAPH_TABLE (MATCH (x:A&B)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW126", 'SELECT r FROM GRAPH_TABLE (MATCH (x:A|B)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW127", 'SELECT r FROM GRAPH_TABLE (MATCH (x:!A)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW128", 'SELECT r FROM GRAPH_TABLE (MATCH (x:%)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW129", 'SELECT r FROM GRAPH_TABLE (MATCH (x:(A))-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
    ("DW130", 'SELECT r FROM GRAPH_TABLE (MATCH (x:Z&A)-[:R]->(t IS T) COLUMNS (x.name AS r))', SQL),
]:
    case(case_id, query, languages, "label_mix")

# DX: what a statement changes follows the expression (0.6.1 changed every source with the edge,
#     which a DETACH DELETE removed), and INSERT and MERGE set `IS A` and `A&B`, where 0.6.1
#     created a node with no label, and refuse `|`, `!`, `%` and parentheses, naming the
#     statement. In corpus order, on a fixture of its own.
for case_id, query in [
    ("DX1", "INSERT (a:A {name: 'Alix', k: 1}), (g:B {name: 'Gus', k: 1}), (v:A:B {name: 'Vincent', k: 1}), (j:C {name: 'Jules', k: 1}), (m {name: 'Mia', k: 1}), (t:T {name: 'Amsterdam', tk: 1}), (a)-[:R]->(t), (g)-[:R]->(t), (v)-[:R]->(t), (j)-[:R]->(t), (m)-[:R]->(t), (t)-[:S]->(a), (t)-[:S]->(g), (t)-[:S]->(v), (t)-[:S]->(j), (t)-[:S]->(m)"),
    ("DX2", 'MATCH (x:A&B)-[:R]->(t:T) SET x.hit = true'),
    ("DX3", 'MATCH (x) RETURN x.name AS n, x.hit AS hit'),
    ("DX4", 'MATCH (x IS A)-[:R]->(t:T) SET x.hit2 = true'),
    ("DX5", 'MATCH (x) RETURN x.name AS n, x.hit2 AS hit'),
    ("DX6", 'MATCH (x:!A)-[:R]->(t:T) REMOVE x.k'),
    ("DX7", 'MATCH (x) RETURN x.name AS n, x.k AS k'),
    ("DX8", 'MATCH (x:A&!B)-[r:R]->(t:T) DELETE r'),
    ("DX9", 'MATCH (x)-[:R]->() RETURN x.name AS n'),
    ("DX10", 'MATCH (x:A&B)-[:R]->(t:T) DETACH DELETE x'),
    ("DX11", 'MATCH (x) RETURN x.name AS n'),
    ("DX12", 'MATCH (x) DETACH DELETE x'),
    ("DX13", 'INSERT (n IS P {k: 1})'),
    ("DX14", 'INSERT (n:P&Q {k: 2})'),
    ("DX15", 'INSERT (n IS P)-[:R]->(m:P&Q {k: 3})'),
    ("DX16", 'MATCH (x) RETURN x.k AS k, size(labels(x)) AS labels'),
    ("DX17", 'INSERT (n:P|Q {k: 9})'),
    ("DX18", 'INSERT (n:!P {k: 9})'),
    ("DX19", 'INSERT (n:% {k: 9})'),
    ("DX20", 'INSERT (n:(P) {k: 9})'),
    ("DX21", 'MERGE (n IS P {k: 1})'),
    ("DX22", 'MERGE (n IS Other {k: 1})'),
    ("DX23", 'MERGE (n:P&Q {k: 1})'),
    ("DX24", 'MERGE (n:P|Q {k: 9})'),
    ("DX25", 'MATCH (x) RETURN x.k AS k, size(labels(x)) AS labels'),
]:
    case(case_id, query, GQL, "label_writes")

# DY: `FROM` with no `FROM NAMED` makes a dataset with no named graphs (SPARQL 1.1 13.2, 13.2.1), so
#     GRAPH finds nothing, where 0.6.1 read every named graph; `FROM NAMED` still lists them, and
#     with no dataset clause the store's are read
for case_id, query in [
    ("DY1", "SELECT ?g ?s FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY2", "SELECT * FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY3", "SELECT ?s FROM <urn:g1> WHERE { GRAPH <urn:g1> { ?s ?p ?o } }"),
    ("DY4", "SELECT ?s FROM <urn:g1> WHERE { GRAPH <urn:g2> { ?s ?p ?o } }"),
    ("DY5", "SELECT ?g FROM <urn:g1> WHERE { GRAPH ?g { } }"),
    ("DY6", "SELECT ?g ?x FROM <urn:g1> WHERE { GRAPH ?g { BIND(1 AS ?x) } }"),
    ("DY7", "SELECT ?x FROM <urn:g1> WHERE { GRAPH <urn:g1> { BIND(1 AS ?x) } }"),
    ("DY8", "SELECT ?s FROM <urn:g1> WHERE { GRAPH <urn:g1> { OPTIONAL { ?s <urn:p> ?o } } }"),
    ("DY9", "SELECT ?g ?s FROM <urn:g1> FROM <urn:g2> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY10", "SELECT ?s FROM <urn:g1> FROM <urn:g2> WHERE { GRAPH <urn:g2> { ?s ?p ?o } }"),
    ("DY11", "SELECT ?g ?s FROM <urn:g1> FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY12", "SELECT ?g ?s FROM <urn:nograph> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY13", "SELECT ?g FROM <urn:nograph> WHERE { GRAPH ?g { } }"),
    ("DY14", "SELECT ?a ?c FROM <urn:g1> WHERE { GRAPH ?g { ?a <urn:q> ?b . ?b <urn:q> ?c } }"),
    ("DY15", "SELECT ?a ?v FROM <urn:g1> WHERE { GRAPH ?g { ?a <urn:q> ?b . ?b <urn:q> ?c . ?a <urn:p> ?v } }"),
    ("DY16", "SELECT ?a ?c FROM <urn:g1> WHERE { GRAPH <urn:g1> { ?a <urn:q> ?b . ?b <urn:q> ?c } }"),
    ("DY17", "SELECT ?s FROM <urn:g1> WHERE { GRAPH ?g { ?s <urn:p> ?o FILTER(?o = 1) } }"),
    ("DY18", "SELECT ?s FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } FILTER(?g = <urn:g1>) }"),
    ("DY19", "SELECT ?s FROM <urn:g1> WHERE { VALUES ?g { <urn:g1> } GRAPH ?g { ?s ?p ?o } }"),
    ("DY20", "SELECT ?s FROM <urn:g1> WHERE { BIND(<urn:g1> AS ?g) GRAPH ?g { ?s ?p ?o } }"),
    ("DY21", "SELECT ?s FROM <urn:g1> WHERE { GRAPH ?g { GRAPH <urn:g1> { ?s ?p ?o } } }"),
    ("DY22", "SELECT DISTINCT ?g FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY23", "SELECT ?g FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } } ORDER BY ?g LIMIT 1"),
    ("DY24", "SELECT (COUNT(*) AS ?c) FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY25", "SELECT (COUNT(*) AS ?c) FROM <urn:g1> WHERE { GRAPH <urn:g1> { ?s ?p ?o } }"),
    ("DY26", "SELECT ?g (COUNT(*) AS ?c) FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } } GROUP BY ?g"),
    ("DY27", "SELECT ?g ?s FROM <urn:g1> WHERE { { SELECT ?g ?s WHERE { GRAPH ?g { ?s <urn:p> ?o } } } }"),
    ("DY28", "SELECT ?g ?c FROM <urn:g1> WHERE { GRAPH ?g { { SELECT (COUNT(*) AS ?c) WHERE { ?s ?p ?o } } } }"),
    ("DY29", "ASK FROM <urn:g1> { GRAPH ?g { ?s ?p ?o } }"),
    ("DY30", "ASK FROM <urn:g1> { GRAPH <urn:g1> { ?s ?p ?o } }"),
    ("DY31", "CONSTRUCT { ?s ?p ?o } FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY32", "CONSTRUCT { ?s ?p ?o } FROM <urn:g1> WHERE { GRAPH <urn:g1> { ?s ?p ?o } }"),
    ("DY33", "DESCRIBE ?s FROM <urn:g1> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY34", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:a> <urn:q>+ ?o } }"),
    ("DY35", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:a> <urn:q>+ ?o } }"),
    ("DY36", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s <urn:q>+ ?o } }"),
    ("DY37", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:a> <urn:q>+ ?o } }"),
    ("DY38", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:a> <urn:q>* ?o } }"),
    ("DY39", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:a> <urn:q>* ?o } }"),
    ("DY40", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s <urn:q>* ?o } }"),
    ("DY41", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:a> <urn:q>* ?o } }"),
    ("DY42", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:a> <urn:q>? ?o } }"),
    ("DY43", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:a> <urn:q>? ?o } }"),
    ("DY44", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s <urn:q>? ?o } }"),
    ("DY45", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:a> <urn:q>? ?o } }"),
    ("DY46", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:a> <urn:q>/<urn:q> ?o } }"),
    ("DY47", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:a> <urn:q>/<urn:q> ?o } }"),
    ("DY48", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s <urn:q>/<urn:q> ?o } }"),
    ("DY49", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:a> <urn:q>/<urn:q> ?o } }"),
    ("DY50", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:a> <urn:q>|<urn:p> ?o } }"),
    ("DY51", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:a> <urn:q>|<urn:p> ?o } }"),
    ("DY52", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s <urn:q>|<urn:p> ?o } }"),
    ("DY53", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:a> <urn:q>|<urn:p> ?o } }"),
    ("DY54", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:b> ^<urn:q> ?o } }"),
    ("DY55", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:b> ^<urn:q> ?o } }"),
    ("DY56", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s ^<urn:q> ?o } }"),
    ("DY57", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:b> ^<urn:q> ?o } }"),
    ("DY58", "SELECT ?g ?o FROM <urn:g1> WHERE { GRAPH ?g { <urn:a> !<urn:p> ?o } }"),
    ("DY59", "SELECT ?o FROM <urn:g1> WHERE { GRAPH <urn:g1> { <urn:a> !<urn:p> ?o } }"),
    ("DY60", "SELECT ?g ?s ?o FROM <urn:g1> WHERE { GRAPH ?g { ?s !<urn:p> ?o } }"),
    ("DY61", "SELECT ?g ?o FROM <urn:nograph> WHERE { GRAPH ?g { <urn:a> !<urn:p> ?o } }"),
    ("DY62", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o }"),
    ("DY63", "SELECT ?s ?o FROM <urn:g1> WHERE { ?s <urn:p> ?o }"),
    ("DY64", "SELECT ?o FROM <urn:g1> FROM <urn:g2> WHERE { <urn:a> <urn:p> ?o }"),
    ("DY65", "SELECT ?s FROM <urn:nograph> WHERE { ?s ?p ?o }"),
    ("DY66", "ASK FROM <urn:g1> { <urn:a> <urn:p> 1 }"),
    ("DY67", "ASK FROM <urn:g1> { <urn:a> <urn:p> 2 }"),
    ("DY68", "CONSTRUCT { ?s <urn:r> ?o } FROM <urn:g1> WHERE { ?s <urn:p> ?o }"),
    ("DY69", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:q>+ ?o }"),
    ("DY70", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:q>* ?o }"),
    ("DY71", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:q>? ?o }"),
    ("DY72", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:q>/<urn:q> ?o }"),
    ("DY73", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:q>|<urn:p> ?o }"),
    ("DY74", "SELECT ?o FROM <urn:g1> WHERE { <urn:b> ^<urn:q> ?o }"),
    ("DY75", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> !<urn:p> ?o }"),
    ("DY76", "SELECT ?o ?g FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o . GRAPH ?g { <urn:a> <urn:p> ?x } }"),
    ("DY77", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o . GRAPH <urn:g1> { <urn:a> <urn:p> ?x } }"),
    ("DY78", "SELECT ?o ?x FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o OPTIONAL { GRAPH ?g { <urn:a> <urn:p> ?x } } }"),
    ("DY79", "SELECT ?o ?x FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o OPTIONAL { GRAPH <urn:g1> { <urn:a> <urn:p> ?x } } }"),
    ("DY80", "SELECT ?o FROM <urn:g1> WHERE { { <urn:a> <urn:p> ?o } UNION { GRAPH ?g { <urn:a> <urn:p> ?o } } }"),
    ("DY81", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o MINUS { GRAPH ?g { <urn:a> <urn:p> ?o } } }"),
    ("DY82", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o MINUS { GRAPH <urn:g1> { <urn:a> <urn:p> ?o } } }"),
    ("DY83", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o FILTER EXISTS { GRAPH ?g { ?s ?p ?y } } }"),
    ("DY84", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o FILTER EXISTS { GRAPH <urn:g1> { ?s ?p ?y } } }"),
    ("DY85", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o FILTER NOT EXISTS { GRAPH ?g { ?s ?p ?y } } }"),
    ("DY86", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o FILTER NOT EXISTS { GRAPH <urn:g1> { ?s ?p ?y } } }"),
    ("DY87", "SELECT ?o FROM <urn:g1> WHERE { <urn:a> <urn:p> ?o FILTER EXISTS { <urn:b> <urn:q> ?y } }"),
    ("DY88", "SELECT ?g ?s FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY89", "SELECT ?g FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { } }"),
    ("DY90", "SELECT ?s FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { ?s <urn:p> ?o } }"),
    ("DY91", "SELECT ?s FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { ?s <urn:p> ?o } }"),
    ("DY92", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { <urn:a> <urn:p> ?o }"),
    ("DY93", "SELECT ?v ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { <urn:a> <urn:p> ?v . GRAPH ?g { <urn:a> <urn:p> ?o } }"),
    ("DY94", "SELECT (COUNT(*) AS ?c) FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY95", "ASK FROM <urn:g1> FROM NAMED <urn:g2> { GRAPH <urn:g1> { ?s ?p ?o } }"),
    ("DY96", "SELECT ?g ?v ?o FROM <urn:g1> FROM NAMED <urn:g1> WHERE { <urn:a> <urn:p> ?v . GRAPH ?g { <urn:a> <urn:p> ?o } }"),
    ("DY97", "SELECT ?s FROM <urn:g1> FROM NAMED <urn:g1> WHERE { GRAPH <urn:g1> { ?s <urn:p> ?o } }"),
    ("DY98", "SELECT ?g ?s FROM NAMED <urn:g2> WHERE { GRAPH ?g { ?s <urn:p> ?o } }"),
    ("DY99", "SELECT ?s FROM NAMED <urn:g2> WHERE { ?s ?p ?o }"),
    ("DY100", "SELECT ?o FROM NAMED <urn:g1> WHERE { <urn:a> <urn:q>+ ?o }"),
    ("DY101", "SELECT ?g ?x FROM <urn:g1> FROM NAMED <urn:nograph> WHERE { GRAPH ?g { BIND(1 AS ?x) } }"),
    ("DY102", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>+ ?o } }"),
    ("DY103", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:x> <urn:q>+ ?o } }"),
    ("DY104", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:x> <urn:q>+ ?o } }"),
    ("DY105", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>+ ?o } }"),
    ("DY106", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>* ?o } }"),
    ("DY107", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:x> <urn:q>* ?o } }"),
    ("DY108", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:x> <urn:q>* ?o } }"),
    ("DY109", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>* ?o } }"),
    ("DY110", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>? ?o } }"),
    ("DY111", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:x> <urn:q>? ?o } }"),
    ("DY112", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:x> <urn:q>? ?o } }"),
    ("DY113", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>? ?o } }"),
    ("DY114", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>/<urn:q> ?o } }"),
    ("DY115", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:x> <urn:q>/<urn:q> ?o } }"),
    ("DY116", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:x> <urn:q>/<urn:q> ?o } }"),
    ("DY117", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>/<urn:q> ?o } }"),
    ("DY118", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>|<urn:p> ?o } }"),
    ("DY119", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:x> <urn:q>|<urn:p> ?o } }"),
    ("DY120", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:x> <urn:q>|<urn:p> ?o } }"),
    ("DY121", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> <urn:q>|<urn:p> ?o } }"),
    ("DY122", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:y> ^<urn:q> ?o } }"),
    ("DY123", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:y> ^<urn:q> ?o } }"),
    ("DY124", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:y> ^<urn:q> ?o } }"),
    ("DY125", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:y> ^<urn:q> ?o } }"),
    ("DY126", "SELECT ?g ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> !<urn:p> ?o } }"),
    ("DY127", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g2> { <urn:x> !<urn:p> ?o } }"),
    ("DY128", "SELECT ?o FROM <urn:g1> FROM NAMED <urn:g2> WHERE { GRAPH <urn:g1> { <urn:x> !<urn:p> ?o } }"),
    ("DY129", "SELECT ?g ?o FROM NAMED <urn:g2> WHERE { GRAPH ?g { <urn:x> !<urn:p> ?o } }"),
    ("DY130", "SELECT ?g ?s WHERE { GRAPH ?g { ?s ?p ?o } }"),
    ("DY131", "SELECT ?g WHERE { GRAPH ?g { } }"),
    ("DY132", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:a> <urn:p> ?o } }"),
    ("DY133", "SELECT ?s WHERE { ?s <urn:p> ?o }"),
    ("DY134", "ASK { GRAPH <urn:g2> { ?s ?p ?o } }"),
    ("DY135", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:a> <urn:q>+ ?o } }"),
    ("DY136", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:a> <urn:q>* ?o } }"),
    ("DY137", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:a> <urn:q>? ?o } }"),
    ("DY138", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:a> <urn:q>/<urn:q> ?o } }"),
    ("DY139", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:a> <urn:q>|<urn:p> ?o } }"),
    ("DY140", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:b> ^<urn:q> ?o } }"),
    ("DY141", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:a> !<urn:p> ?o } }"),
]:
    case(case_id, query, SPARQL, "rdf_graphs")

# DZ: `WITH` is not a dataset clause (SPARQL 1.1 Update 3.1.3): GRAPH in its WHERE reads the store's
#     named graphs. In corpus order, each update followed by the read that shows it
for case_id, query in [
    ("DZ1", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?g } WHERE { GRAPH ?g { ?s <urn:p> ?o } }"),
    ("DZ2", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ3", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?g } WHERE { GRAPH ?g { } }"),
    ("DZ4", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ5", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?o } WHERE { GRAPH <urn:g2> { <urn:x> <urn:q> ?o } }"),
    ("DZ6", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ7", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?o } WHERE { GRAPH <urn:g1> { <urn:a> <urn:p> ?o } }"),
    ("DZ8", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ9", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?o } WHERE { GRAPH <urn:g2> { <urn:x> <urn:q>+ ?o } }"),
    ("DZ10", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ11", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?g } WHERE { GRAPH ?g { <urn:a> <urn:p>? ?o } }"),
    ("DZ12", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ13", "WITH <urn:g1> INSERT { <urn:r> <urn:saw> ?o } WHERE { <urn:a> <urn:p> ?o }"),
    ("DZ14", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:saw> ?o } }"),
    ("DZ15", "WITH <urn:g1> DELETE { <urn:a> <urn:p> ?o } WHERE { GRAPH <urn:g1> { <urn:a> <urn:p> ?o } }"),
    ("DZ16", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:a> <urn:p> ?o } }"),
    # DZ3 again with an object no earlier case wrote, so its read shows which graphs `{ }` matched
    ("DZ17", "WITH <urn:g1> INSERT { <urn:r> <urn:empty> ?g } WHERE { GRAPH ?g { } }"),
    ("DZ18", "SELECT ?o WHERE { GRAPH <urn:g1> { <urn:r> <urn:empty> ?o } }"),
]:
    case(case_id, query, SPARQL, "rdf_graphs_writes")

# EA: the zero-length step of `?` (SPARQL 1.1 18.4): 0.6.1 kept every subject of the predicate for a
#     variable and a term, gave false for a term and itself, and read only the predicate's ends for
#     two variables; `*` and `+` are the same in both
for case_id, query in [
    ("EA1", "SELECT ?s WHERE { ?s <urn:q>? <urn:a> }"),
    ("EA2", "SELECT ?s WHERE { ?s <urn:q>? <urn:b> }"),
    ("EA3", "SELECT ?s WHERE { ?s <urn:q>? <urn:d> }"),
    ("EA4", "SELECT ?s WHERE { ?s <urn:q>? <urn:nothing> }"),
    ("EA5", "SELECT ?o WHERE { <urn:a> <urn:q>? ?o }"),
    ("EA6", "SELECT ?o WHERE { <urn:nothing> <urn:q>? ?o }"),
    ("EA7", "ASK { <urn:a> <urn:q>? <urn:a> }"),
    ("EA8", "ASK { <urn:d> <urn:q>? <urn:d> }"),
    ("EA9", "ASK { <urn:nothing> <urn:q>? <urn:nothing> }"),
    ("EA10", "ASK { <urn:a> <urn:q>? <urn:b> }"),
    ("EA11", "ASK { <urn:a> <urn:q>? <urn:c> }"),
    ("EA12", "SELECT ?s ?o WHERE { ?s <urn:q>? ?o }"),
    ("EA13", "SELECT ?s WHERE { ?s <urn:q>? ?s }"),
    ("EA14", "SELECT ?s ?o WHERE { GRAPH <urn:g> { ?s <urn:q>? ?o } }"),
    ("EA15", "SELECT ?s WHERE { GRAPH <urn:g> { ?s <urn:q>? <urn:a> } }"),
    ("EA16", "ASK { GRAPH <urn:g> { <urn:b> <urn:q>? <urn:b> } }"),
    ("EA17", "SELECT ?s WHERE { ?s <urn:q>* <urn:a> }"),
    ("EA18", "SELECT ?o WHERE { <urn:a> <urn:q>* ?o }"),
    ("EA19", "ASK { <urn:d> <urn:q>* <urn:d> }"),
    ("EA20", "ASK { <urn:nothing> <urn:q>* <urn:nothing> }"),
    ("EA21", "SELECT ?s ?o WHERE { ?s <urn:q>* ?o }"),
    ("EA22", "ASK { <urn:a> <urn:q>+ <urn:a> }"),
    ("EA23", "SELECT ?s ?o WHERE { ?s <urn:q>+ ?o }"),
]:
    case(case_id, query, SPARQL, "rdf_paths")

# EB: a group is its own scope (SPARQL 1.1 18.2.2, 18.3.2.7): 0.6.1 merged a nested group of one FILTER, BIND,
#     OPTIONAL or MINUS into the group around it
for case_id, query in [
    ("EB1", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?x { FILTER(?x > 0) } }"),
    ("EB2", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { FILTER(BOUND(?s)) } }"),
    ("EB3", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { FILTER(!BOUND(?s)) } }"),
    ("EB4", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { FILTER(1 > 0) } }"),
    ("EB5", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { FILTER(1 > 2) } }"),
    ("EB6", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?x { { FILTER(?x > 0) } } }"),
    ("EB7", "PREFIX : <urn:> SELECT ?s WHERE { { FILTER(?s = :a) } ?s :t :k }"),
    ("EB8", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { FILTER(?s = :a) } ?s :q ?x }"),
    ("EB9", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?x { ?s :q ?y FILTER(?x > 0) } }"),
    ("EB10", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?x { ?s :q ?y FILTER(?y > 0) } }"),
    ("EB11", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?x FILTER(?x > 0) }"),
    ("EB12", "PREFIX : <urn:> SELECT ?s ?y WHERE { ?s :t :k { BIND(?s AS ?y) } }"),
    ("EB13", "PREFIX : <urn:> SELECT ?s ?y WHERE { ?s :t :k { BIND(1 AS ?y) } }"),
    ("EB14", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { BIND(:a AS ?s) } }"),
    ("EB15", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { OPTIONAL { ?s :p ?o } } }"),
    ("EB16", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { OPTIONAL { ?s :none ?o } } }"),
    ("EB17", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { OPTIONAL { ?s :p ?o FILTER(?o = :c) } } }"),
    ("EB18", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k OPTIONAL { ?s :p ?o } }"),
    ("EB19", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { MINUS { ?s :p ?o } } }"),
    ("EB20", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k MINUS { ?s :p ?o } }"),
    ("EB21", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?x OPTIONAL { FILTER(?x > 5) } }"),
    ("EB22", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k OPTIONAL { { FILTER(?s = :a) } } }"),
    ("EB23", "PREFIX : <urn:> SELECT ?s WHERE { { { FILTER(1 > 2) } } UNION { ?s :p ?o } }"),
    ("EB24", "PREFIX : <urn:> SELECT ?s WHERE { GRAPH :g { ?s :t :k { FILTER(BOUND(?s)) } } }"),
    ("EB25", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { ?s :p ?o } }"),
    ("EB26", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { { ?s :p ?o } UNION { ?s :none ?o } } }"),
    ("EB27", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { GRAPH :g { ?s :t :k } } }"),
    ("EB28", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { SELECT ?s WHERE { ?s :p ?o } } }"),
    ("EB29", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { VALUES ?s { :a } } }"),
    ("EB30", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k { } }"),
]:
    case(case_id, query, SPARQL, "rdf_nested")

# EC: EXISTS reads the row by the SPARQL 1.2 draft's definition: 0.6.1 ran the sub-query without it, so a variable
#     of the row in a filter was unbound, and a variable of the row in a sub-SELECT was not reached
for case_id, query in [
    ("EC1", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { ?s :p ?o } }"),
    ("EC2", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { ?s :p ?o } }"),
    ("EC3", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { FILTER(?s = :a) } }"),
    ("EC4", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { FILTER(?s = :a) } }"),
    ("EC5", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o FILTER(?s = :a) } }"),
    ("EC6", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o FILTER(?s = :a) } }"),
    ("EC7", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o { FILTER(?s = :a) } } }"),
    ("EC8", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o { FILTER(?s = :a) } } }"),
    ("EC9", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o OPTIONAL { ?s :p ?y } } }"),
    ("EC10", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o OPTIONAL { ?s :p ?y } } }"),
    ("EC11", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o OPTIONAL { :d :q ?y FILTER(?s = :a) } } }"),
    ("EC12", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o OPTIONAL { :d :q ?y FILTER(?s = :a) } } }"),
    ("EC13", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { ?s :t :k MINUS { ?s :t :k } } }"),
    ("EC14", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { ?s :t :k MINUS { ?s :t :k } } }"),
    ("EC15", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o MINUS { :d :q :e } } }"),
    ("EC16", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o MINUS { :d :q :e } } }"),
    ("EC17", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o MINUS { :nobody :q ?z } } }"),
    ("EC18", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o MINUS { :nobody :q ?z } } }"),
    ("EC19", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { BIND(:a AS ?s) } }"),
    ("EC20", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { BIND(:a AS ?s) } }"),
    ("EC21", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { BIND(?s AS ?y) FILTER(?y = :a) } }"),
    ("EC22", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { BIND(?s AS ?y) FILTER(?y = :a) } }"),
    ("EC23", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT ?s { ?s :p ?o } } }"),
    ("EC24", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT ?s { ?s :p ?o } } }"),
    ("EC25", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT ?o { ?s :p ?o } } }"),
    ("EC26", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT ?o { ?s :p ?o } } }"),
    ("EC27", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT ?o { ?x :p ?o FILTER(?x = ?s) } } }"),
    ("EC28", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT ?o { ?x :p ?o FILTER(?x = ?s) } } }"),
    ("EC29", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT ?s { ?s :t :k } LIMIT 1 } }"),
    ("EC30", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT ?s { ?s :t :k } LIMIT 1 } }"),
    ("EC31", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT (COUNT(*) AS ?n) { ?s :p ?o } } }"),
    ("EC32", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT (COUNT(*) AS ?n) { ?s :p ?o } } }"),
    ("EC33", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT ?s (COUNT(*) AS ?n) { ?s :p ?o } GROUP BY ?s } }"),
    ("EC34", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT ?s (COUNT(*) AS ?n) { ?s :p ?o } GROUP BY ?s } }"),
    ("EC35", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT ?k { :d :q ?k } GROUP BY ?k HAVING(?s = :a) } }"),
    ("EC36", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT ?k { :d :q ?k } GROUP BY ?k HAVING(?s = :a) } }"),
    ("EC37", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { SELECT (?s AS ?y) { :d :q ?o } } }"),
    ("EC38", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { SELECT (?s AS ?y) { :d :q ?o } } }"),
    ("EC39", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { { ?s :p ?o } UNION { :d :q ?z FILTER(?s = :b) } } }"),
    ("EC40", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { { ?s :p ?o } UNION { :d :q ?z FILTER(?s = :b) } } }"),
    ("EC41", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { GRAPH <urn:g> { ?s :r* ?y } } }"),
    ("EC42", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { GRAPH <urn:g> { ?s :r* ?y } } }"),
    ("EC43", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o FILTER EXISTS { ?s :p ?y } } }"),
    ("EC44", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o FILTER EXISTS { ?s :p ?y } } }"),
    ("EC45", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER EXISTS { :d :q ?o FILTER(BOUND(?s)) } }"),
    ("EC46", "PREFIX : <urn:> SELECT ?s WHERE { ?s :t :k FILTER NOT EXISTS { :d :q ?o FILTER(BOUND(?s)) } }"),
]:
    case(case_id, query, SPARQL, "rdf_per_row")

# ED: `?` over a sequence or an alternative, refused in 0.6.1, and over an inverse, read as one predicate
for case_id, query in [
    ("ED1", "SELECT ?o WHERE { <urn:a> (<urn:q>/<urn:q>)? ?o }"),
    ("ED2", "SELECT ?s WHERE { ?s (<urn:q>/<urn:q>)? <urn:c> }"),
    ("ED3", "SELECT ?s WHERE { ?s (<urn:q>/<urn:q>)? <urn:d> }"),
    ("ED4", "ASK { <urn:d> (<urn:q>/<urn:q>)? <urn:d> }"),
    ("ED5", "ASK { <urn:a> (<urn:q>/<urn:q>)? <urn:c> }"),
    ("ED6", "ASK { <urn:a> (<urn:q>/<urn:q>)? <urn:b> }"),
    ("ED7", "SELECT ?s ?o WHERE { ?s (<urn:q>/<urn:q>)? ?o }"),
    ("ED8", "SELECT ?o WHERE { <urn:d> (<urn:q>|<urn:p>)? ?o }"),
    ("ED9", "SELECT ?s WHERE { ?s (<urn:q>|<urn:p>)? <urn:a> }"),
    ("ED10", "ASK { <urn:c> (<urn:q>|<urn:p>)? <urn:c> }"),
    ("ED11", "SELECT ?s ?o WHERE { ?s (<urn:q>|<urn:p>)? ?o }"),
    ("ED12", "SELECT ?o WHERE { <urn:a> ^<urn:q>? ?o }"),
    ("ED13", "SELECT ?s WHERE { ?s ^<urn:q>? <urn:a> }"),
    ("ED14", "ASK { <urn:d> ^<urn:q>? <urn:d> }"),
    ("ED15", "SELECT ?s ?o WHERE { ?s ^<urn:q>? ?o }"),
    ("ED16", "SELECT ?o WHERE { GRAPH <urn:g> { <urn:z> (<urn:q>/<urn:q>)? ?o } }"),
    ("ED17", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:z> (<urn:q>/<urn:q>)? ?o } }"),
    ("ED18", "SELECT ?o WHERE { GRAPH <urn:g> { <urn:a> (<urn:q>|<urn:p>)? ?o } }"),
    ("ED19", "SELECT ?o WHERE { GRAPH <urn:g> { <urn:a> ^<urn:q>? ?o } }"),
    ("ED20", "SELECT ?s ?o WHERE { ?s <urn:q> <urn:c> . ?s (<urn:q>/<urn:q>)? ?o }"),
    ("ED21", "SELECT ?o WHERE { <urn:e> <urn:q>/(<urn:q>/<urn:q>)? ?o }"),
]:
    case(case_id, query, SPARQL, "rdf_complex_paths")

# EF: `?` gives a term once where a self-loop and the zero-length step both give it (SPARQL 1.1 18.4),
#     and two bound ends hold of the same term, in the graph or not; 0.6.1 doubled and missed them
for case_id, query in [
    ("EF1", "SELECT ?o WHERE { <urn:l> <urn:q>? ?o }"),
    ("EF2", "SELECT ?s WHERE { ?s <urn:q>? <urn:l> }"),
    ("EF3", "SELECT ?o WHERE { <urn:l> ^<urn:q>? ?o }"),
    ("EF4", "SELECT ?s WHERE { ?s ^<urn:q>? <urn:l> }"),
    ("EF5", "SELECT ?o WHERE { <urn:l> <urn:q>* ?o }"),
    ("EF6", "SELECT ?o WHERE { <urn:l> <urn:q>+ ?o }"),
    ("EF7", "SELECT ?o WHERE { <urn:x> <urn:q>? ?o }"),
    ("EF8", "SELECT ?o WHERE { <urn:m> <urn:q>? ?o }"),
    ("EF9", "SELECT ?o WHERE { <urn:s> <urn:p>? ?o }"),
    ("EF10", "SELECT ?o WHERE { <urn:l> <urn:nopredicate>? ?o }"),
    ("EF11", "SELECT ?s WHERE { ?s <urn:nopredicate>? <urn:l> }"),
    ("EF12", "SELECT ?o WHERE { <urn:none> <urn:q>? ?o }"),
    ("EF13", "SELECT ?s WHERE { ?s <urn:q>? <urn:none> }"),
    ("EF14", "SELECT ?o WHERE { GRAPH <urn:g> { <urn:l> <urn:q>? ?o } }"),
    ("EF15", "SELECT ?g ?o WHERE { GRAPH ?g { <urn:l> <urn:q>? ?o } }"),
    ("EF16", "SELECT ?g ?s WHERE { GRAPH ?g { ?s <urn:q>? <urn:y> } }"),
    ("EF17", "SELECT ?o FROM <urn:g> FROM <urn:h> WHERE { <urn:l> <urn:q>? ?o }"),
    ("EF18", "SELECT ?s FROM <urn:g> FROM <urn:h> WHERE { ?s <urn:q>? <urn:k> }"),
    ("EF19", "SELECT ?s ?o WHERE { ?s <urn:t> <urn:k> . ?s <urn:q>? ?o }"),
    ("EF20", "SELECT ?s ?o WHERE { ?o <urn:t> <urn:k> . ?s <urn:q>? ?o }"),
    ("EF21", "ASK { <urn:l> <urn:q>? <urn:l> }"),
    ("EF22", "ASK { <urn:m> <urn:q>? <urn:m> }"),
    ("EF23", "ASK { <urn:l> <urn:q>? <urn:m> }"),
    ("EF24", "ASK { <urn:m> <urn:q>? <urn:l> }"),
    ("EF25", "ASK { <urn:m> ^<urn:q>? <urn:l> }"),
    ("EF26", "ASK { <urn:l> <urn:q>? <urn:none> }"),
    ("EF27", "ASK { <urn:none> <urn:q>? <urn:l> }"),
    ("EF28", "ASK { <urn:none> <urn:q>? <urn:none> }"),
    ("EF29", "ASK { <urn:none> <urn:q>? <urn:none2> }"),
    ("EF30", "ASK { <urn:l> <urn:nopredicate>? <urn:l> }"),
    ("EF31", "ASK { <urn:l> <urn:nopredicate>? <urn:m> }"),
    ("EF32", "ASK { <urn:s> <urn:p>? 1 }"),
    ("EF33", "ASK { <urn:s> <urn:p>? 3 }"),
    ("EF34", "ASK { <urn:l> <urn:q>* <urn:none> }"),
    ("EF35", "ASK { <urn:none> <urn:q>* <urn:l> }"),
    ("EF36", "ASK { <urn:none> <urn:q>* <urn:none> }"),
    ("EF37", "ASK { <urn:x> <urn:q>* <urn:m> }"),
    ("EF38", "ASK { <urn:m> <urn:q>* <urn:x> }"),
    ("EF39", "ASK { <urn:l> <urn:q>+ <urn:l> }"),
    ("EF40", "ASK { <urn:m> <urn:q>+ <urn:m> }"),
    ("EF41", "ASK { GRAPH <urn:g> { <urn:l> <urn:q>? <urn:k> } }"),
    ("EF42", "ASK { GRAPH <urn:g> { <urn:l> <urn:q>? <urn:m> } }"),
    ("EF43", "ASK { GRAPH <urn:none> { <urn:l> <urn:q>? <urn:l> } }"),
    ("EF44", "SELECT * WHERE { <urn:l> <urn:q>? <urn:l> }"),
    ("EF45", "SELECT * WHERE { <urn:l> <urn:q>? <urn:none> }"),
]:
    case(case_id, query, SPARQL, "rdf_one_step")

# EG: a test of EXISTS inside GRAPH reads the graph at hand through a sub-SELECT, and IF(EXISTS ...) in an
#     OPTIONAL's FILTER reads each pair
for case_id, query, fixture in [
    ("EG1", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(EXISTS { ?s :q ?x }) } }", "rdf_exists_in_graphs"),
    ("EG2", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(EXISTS { { SELECT ?s WHERE { ?s :q ?x } } }) } }", "rdf_exists_in_graphs"),
    ("EG3", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(NOT EXISTS { ?s :q ?x }) } }", "rdf_exists_in_graphs"),
    ("EG4", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(NOT EXISTS { { SELECT ?s WHERE { ?s :q ?x } } }) } }", "rdf_exists_in_graphs"),
    ("EG5", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(EXISTS { { SELECT ?x WHERE { ?s :q ?x } } }) } }", "rdf_exists_in_graphs"),
    ("EG6", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(EXISTS { { SELECT (COUNT(*) AS ?n) WHERE { ?s :q ?x } } FILTER(?n > 0) }) } }", "rdf_exists_in_graphs"),
    ("EG7", "PREFIX : <urn:> SELECT ?g ?s ?e WHERE { GRAPH ?g { ?s :p ?o BIND(EXISTS { { SELECT ?s WHERE { ?s :q ?x } } } AS ?e) } }", "rdf_exists_in_graphs"),
    ("EG8", "PREFIX : <urn:> SELECT ?s WHERE { GRAPH <urn:g1> { ?s :p ?o FILTER(EXISTS { { SELECT ?s WHERE { ?s :q ?x } } }) } }", "rdf_exists_in_graphs"),
    ("EG9", "PREFIX : <urn:> SELECT ?s WHERE { ?s :q ?o FILTER(EXISTS { { SELECT ?s WHERE { ?s :q ?x } } }) }", "rdf_exists_in_graphs"),
    ("EG10", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(EXISTS { GRAPH <urn:g2> { ?s :q ?x } }) } }", "rdf_exists_in_graphs"),
    ("EG11", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(EXISTS { GRAPH ?g { ?s :q ?x } }) } }", "rdf_exists_in_graphs"),
    ("EG12", "PREFIX : <urn:> SELECT ?g ?s WHERE { GRAPH ?g { ?s :p ?o FILTER(IF(EXISTS { { SELECT ?s WHERE { ?s :q ?x } } }, true, false)) } }", "rdf_exists_in_graphs"),
    ("EG13", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { ?o :r ?z }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG14", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { ?o :nothing ?z }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG15", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { ?o :r ?z }, false, true)) } }", "rdf_exists_in_optionals"),
    ("EG16", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { ?o :m ?s }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG17", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { :a :p ?o FILTER(IF(EXISTS { ?s :p :d }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG18", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { :c :r 1 }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG19", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { { SELECT ?o WHERE { ?o :r ?z } } }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG20", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { SELECT ?z { ?x :r ?z FILTER(?x = ?o) } }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG21", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(?s = :a && IF(EXISTS { ?o :r ?z }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG22", "PREFIX : <urn:> SELECT ?s ?o WHERE { ?s :t :k OPTIONAL { ?s :p ?o FILTER(!IF(EXISTS { ?o :r ?z }, true, false)) } }", "rdf_exists_in_optionals"),
    ("EG23", "PREFIX : <urn:> SELECT ?s ?o WHERE { GRAPH <urn:o> { ?s :t :k OPTIONAL { ?s :p ?o FILTER(IF(EXISTS { ?o :r ?z }, true, false)) } } }", "rdf_exists_in_optionals"),
]:
    case(case_id, query, SPARQL, fixture)

# EH: `=` across kinds is false in GQL and Cypher (ISO/IEC 39075 19.3, openCypher): a string equals no
#     number, whatever it spells; numbers stay one kind, so 42 = 42.0. 0.6.1 read '042' as 42
for case_id, query, fixture in [
    ("EH1", "MATCH (d:Doc) WHERE d.p = 42 RETURN d.n AS n", "mixed"),
    ("EH2", "MATCH (d:Doc) WHERE d.p = '42' RETURN d.n AS n", "mixed"),
    ("EH3", "MATCH (d:Doc) WHERE d.p = '042' RETURN d.n AS n", "mixed"),
    ("EH4", "MATCH (d:Doc) WHERE d.p <> 42 RETURN d.n AS n", "mixed"),
    ("EH5", "MATCH (d:Doc {p: 42}) RETURN d.n AS n", "mixed"),
    ("EH6", "MATCH (d:Doc {p: '42.0'}) RETURN d.n AS n", "mixed"),
    ("EH7", "MATCH (d:Doc) WHERE d.p IN [42, 'abc'] RETURN d.n AS n", "mixed"),
    ("EH8", "MATCH (d:Doc) WHERE d.p IN ['42', '042'] RETURN d.n AS n", "mixed"),
    ("EH9", "MATCH (d:Doc) RETURN d.n AS n, CASE d.p WHEN 42 THEN 'number' WHEN '42' THEN 'text' ELSE 'other' END AS k", "mixed"),
    ("EH10", "UNWIND [42, '42', 42.0, '042'] AS x RETURN DISTINCT x", "mixed"),
    ("EH11", "UNWIND [42, '42', 42.0, '042'] AS x RETURN x, count(*) AS c", "mixed"),
    ("EH12", "RETURN '42' = 42 AS a, '042' = 42 AS b, '42' <> 42 AS c, 42 = 42.0 AS d, [1] = ['1'] AS e, {a: 1} = {a: '1'} AS f", "mixed"),
    ("EH13", "RETURN 'true' = true AS a, '2024-01-01' = date('2024-01-01') AS b, 0 = false AS c", "mixed"),
    ("EH14", "MATCH (a:Doc {n: 'int'}) MATCH (b:Doc) WHERE id(b) = toString(id(a)) RETURN b.n AS n", "mixed"),
    ("EH15", "MATCH (a:Doc), (b:Doc) WHERE a.p = b.p AND a.n < b.n RETURN a.n AS a, b.n AS b", "mixed"),
    ("EH16", "MATCH (d:Doc) WHERE d.p = 42 RETURN d.n AS n", "mixed_indexed"),
    ("EH17", "MATCH (d:Doc) WHERE d.p = '42' RETURN d.n AS n", "mixed_indexed"),
    ("EH18", "MATCH (d:Doc) WHERE d.p = '042' RETURN d.n AS n", "mixed_indexed"),
    ("EH19", "MATCH (d:Doc) WHERE d.p <> 42 RETURN d.n AS n", "mixed_indexed"),
    ("EH20", "MATCH (d:Doc {p: 42}) RETURN d.n AS n", "mixed_indexed"),
    ("EH21", "MATCH (d:Doc {p: '42.0'}) RETURN d.n AS n", "mixed_indexed"),
    ("EH22", "MATCH (d:Doc) WHERE d.p IN [42, 'abc'] RETURN d.n AS n", "mixed_indexed"),
    ("EH23", "MATCH (d:Doc) WHERE d.p IN ['42', '042'] RETURN d.n AS n", "mixed_indexed"),
    ("EH24", "MATCH (d:Doc) RETURN d.n AS n, CASE d.p WHEN 42 THEN 'number' WHEN '42' THEN 'text' ELSE 'other' END AS k", "mixed_indexed"),
    ("EH25", "UNWIND [42, '42', 42.0, '042'] AS x RETURN DISTINCT x", "mixed_indexed"),
    ("EH26", "UNWIND [42, '42', 42.0, '042'] AS x RETURN x, count(*) AS c", "mixed_indexed"),
    ("EH27", "RETURN '42' = 42 AS a, '042' = 42 AS b, '42' <> 42 AS c, 42 = 42.0 AS d, [1] = ['1'] AS e, {a: 1} = {a: '1'} AS f", "mixed_indexed"),
    ("EH28", "RETURN 'true' = true AS a, '2024-01-01' = date('2024-01-01') AS b, 0 = false AS c", "mixed_indexed"),
    ("EH29", "MATCH (a:Doc {n: 'int'}) MATCH (b:Doc) WHERE id(b) = toString(id(a)) RETURN b.n AS n", "mixed_indexed"),
    ("EH30", "MATCH (a:Doc), (b:Doc) WHERE a.p = b.p AND a.n < b.n RETURN a.n AS a, b.n AS b", "mixed_indexed"),
]:
    case(case_id, query, BOTH, fixture)

# EI: a null inside a list or a record compares Unknown when no pair is False (ISO/IEC 39075 19.3 GR 2
#     b ii, iii); 0.6.1 gave `[null] = [null]` true and `[1] = [null]` false; a key with a null meets nothing
for case_id, query in [
    ("EI1", "RETURN [null] = [null] AS eq, [null] <> [null] AS ne"),
    ("EI2", "RETURN [1] = [null] AS eq, [1] <> [null] AS ne"),
    ("EI3", "RETURN [1, null] = [1, 2] AS eq, [1, null] <> [1, 2] AS ne"),
    ("EI4", "RETURN [1, 2] = [null, 3] AS eq, [1, 2] <> [null, 3] AS ne"),
    ("EI5", "RETURN [1] = [1, null] AS eq, [1] <> [1, null] AS ne"),
    ("EI6", "RETURN [] = [] AS eq, [] <> [] AS ne"),
    ("EI7", "RETURN {a: 1} = {a: null} AS eq, {a: 1} <> {a: null} AS ne"),
    ("EI8", "RETURN {a: 1, b: null} = {a: 2, b: null} AS eq, {a: 1, b: null} <> {a: 2, b: null} AS ne"),
    ("EI9", "RETURN [[null]] = [[null]] AS eq, [[null]] <> [[null]] AS ne"),
    ("EI10", "RETURN [[1, null]] = [[2, null]] AS eq, [[1, null]] <> [[2, null]] AS ne"),
    ("EI11", "RETURN {a: [null]} = {a: [null]} AS eq, {a: [null]} <> {a: [null]} AS ne"),
    ("EI12", "RETURN [{a: null}] = [{a: 1}] AS eq, [{a: null}] <> [{a: 1}] AS ne"),
    ("EI13", "MATCH (n:A) WHERE NOT (n.k = [null]) RETURN n.name AS n"),
    ("EI14", "MATCH (n:A {k: [null]}) RETURN n.name AS n"),
    ("EI15", "MATCH (a:A), (b:B) WHERE a.k = b.k RETURN a.name AS n"),
    ("EI16", "RETURN [null] IN [[null]] AS r"),
    ("EI17", "UNWIND [[null], [null]] AS x RETURN count(DISTINCT x) AS c"),
]:
    case(case_id, query, BOTH, "empty_with_null_keys")

# EJ: list concatenation. GQL joins two lists with `||` (ISO/IEC 39075); Cypher joins with `+`, and `+` of a
#     list and one value appends or prepends it (openCypher). 0.6.1 gave null for all but `[1] + [2]`
for case_id, query, languages in [
    ("EJ1", "RETURN [1, 2] || [3] AS r", GQL),
    ("EJ2", "RETURN [] || [1] AS r, [1] || [] AS s", GQL),
    ("EJ3", "RETURN [1] || null AS r, null || [1] AS s", GQL),
    ("EJ4", "RETURN size([[1]] || [[2, 3]]) AS r, [1] || [null] AS s", GQL),
    ("EJ5", "RETURN ['Alix'] || ['Gus'] AS r, [1] || ['a'] AS s", GQL),
    ("EJ6", "LET a = [1, 2], b = [3] RETURN a || b AS r", GQL),
    ("EJ7", "RETURN [1, 2] + [3] AS r", BOTH),
    ("EJ8", "RETURN [1, 2] + 3 AS r, 0 + [1, 2] AS s, [] + 1 AS t", CYPHER),
    ("EJ9", "RETURN ['Alix'] + 'Gus' AS r, [1] + [[2]] AS s", CYPHER),
    ("EJ10", "WITH [1, 2] AS a, 3 AS k RETURN a + k AS r, k + a AS s", CYPHER),
    ("EJ11", "RETURN 'Ali' || 'x' AS r", GQL),
    ("EJ12", "RETURN [1, 2] || null AS r, null || [1, 2] AS s, [1] || [null] AS t", GQL),
    ("EJ13", "RETURN [1, 2] + null AS r, null + [1, 2] AS s, null + 1 AS t", CYPHER),
]:
    case(case_id, query, languages, "empty")

# EE: a range across kinds (GA04 b): GQL orders by kind, text before numbers; Cypher gives null. A string
#     never reads as a number. 0.6.1's filter read '50' as 50, while its range read left it out
for case_id, query in [
    ("EE1", "MATCH (n:L) WHERE n.k > 5 RETURN n.r"),
    ("EE2", "MATCH (n:L) WHERE n.k >= 5 RETURN n.r"),
    ("EE3", "MATCH (n:L) WHERE n.k < 5 RETURN n.r"),
    ("EE4", "MATCH (n:L) WHERE n.k <= 5 RETURN n.r"),
    ("EE5", "MATCH (n:L) WHERE n.k > 42 RETURN n.r"),
    ("EE6", "MATCH (n:L) WHERE n.k >= 42 RETURN n.r"),
    ("EE7", "MATCH (n:L) WHERE n.k < 42 RETURN n.r"),
    ("EE8", "MATCH (n:L) WHERE n.k <= 42 RETURN n.r"),
    ("EE9", "MATCH (n:L) WHERE n.k > 42.0 RETURN n.r"),
    ("EE10", "MATCH (n:L) WHERE n.k >= 42.0 RETURN n.r"),
    ("EE11", "MATCH (n:L) WHERE n.k < 42.0 RETURN n.r"),
    ("EE12", "MATCH (n:L) WHERE n.k <= 42.0 RETURN n.r"),
    ("EE13", "MATCH (n:L) WHERE n.k > 1.5 RETURN n.r"),
    ("EE14", "MATCH (n:L) WHERE n.k >= 1.5 RETURN n.r"),
    ("EE15", "MATCH (n:L) WHERE n.k < 1.5 RETURN n.r"),
    ("EE16", "MATCH (n:L) WHERE n.k <= 1.5 RETURN n.r"),
    ("EE17", "MATCH (n:L) WHERE n.k > 1.0e3 RETURN n.r"),
    ("EE18", "MATCH (n:L) WHERE n.k >= 1.0e3 RETURN n.r"),
    ("EE19", "MATCH (n:L) WHERE n.k < 1.0e3 RETURN n.r"),
    ("EE20", "MATCH (n:L) WHERE n.k <= 1.0e3 RETURN n.r"),
    ("EE21", "MATCH (n:L) WHERE n.k > '5' RETURN n.r"),
    ("EE22", "MATCH (n:L) WHERE n.k >= '5' RETURN n.r"),
    ("EE23", "MATCH (n:L) WHERE n.k < '5' RETURN n.r"),
    ("EE24", "MATCH (n:L) WHERE n.k <= '5' RETURN n.r"),
    ("EE25", "MATCH (n:L) WHERE n.k > '42' RETURN n.r"),
    ("EE26", "MATCH (n:L) WHERE n.k >= '42' RETURN n.r"),
    ("EE27", "MATCH (n:L) WHERE n.k < '42' RETURN n.r"),
    ("EE28", "MATCH (n:L) WHERE n.k <= '42' RETURN n.r"),
    ("EE29", "MATCH (n:L) WHERE n.k > '4.2e1' RETURN n.r"),
    ("EE30", "MATCH (n:L) WHERE n.k >= '4.2e1' RETURN n.r"),
    ("EE31", "MATCH (n:L) WHERE n.k < '4.2e1' RETURN n.r"),
    ("EE32", "MATCH (n:L) WHERE n.k <= '4.2e1' RETURN n.r"),
    ("EE33", "MATCH (n:L) WHERE n.k > 'Alix' RETURN n.r"),
    ("EE34", "MATCH (n:L) WHERE n.k >= 'Alix' RETURN n.r"),
    ("EE35", "MATCH (n:L) WHERE n.k < 'Alix' RETURN n.r"),
    ("EE36", "MATCH (n:L) WHERE n.k <= 'Alix' RETURN n.r"),
    ("EE37", "MATCH (n:L) WHERE n.k > true RETURN n.r"),
    ("EE38", "MATCH (n:L) WHERE n.k >= true RETURN n.r"),
    ("EE39", "MATCH (n:L) WHERE n.k < true RETURN n.r"),
    ("EE40", "MATCH (n:L) WHERE n.k <= true RETURN n.r"),
    ("EE41", "MATCH (n:L) WHERE n.k > null RETURN n.r"),
    ("EE42", "MATCH (n:L) WHERE n.k >= null RETURN n.r"),
    ("EE43", "MATCH (n:L) WHERE n.k < null RETURN n.r"),
    ("EE44", "MATCH (n:L) WHERE n.k <= null RETURN n.r"),
    ("EE45", "MATCH (n:L) WHERE n.k >= 5 AND n.k < 50 RETURN n.r"),
    ("EE46", "MATCH (n:L) WHERE n.k > 5 AND n.k <= '50' RETURN n.r"),
    ("EE47", "MATCH (n:L) WHERE n.k >= '5' AND n.k < '50' RETURN n.r"),
    ("EE48", "MATCH (n:L) WHERE 5 < n.k RETURN n.r"),
    ("EE49", "MATCH (n) WHERE n.k > 5 RETURN n.r"),
    ("EE50", "MATCH (n:L) WHERE n.k > 5 RETURN count(n)"),
]:
    case(case_id, query, BOTH, "range_keys")


# EK: a variable named twice in one pattern binds one element, on the fixture with a self-loop
#     beside ordinary edges: the loop alone (EK1), with two labels (EK2), with a property only
#     another node has (EK3), in EXISTS (EK4), in OPTIONAL MATCH (EK5), from a parameter (EK6).
#     GQL and SQL/PGQ repeat elements, Cypher does not (edge isomorphism): a two-hop cycle takes
#     the loop twice in GQL (EK7) and never in Cypher (EK8), and so do one edge variable twice
#     (EK9, EK10) and a closed variable-length path (EK11, EK12); SQL/PGQ as GQL (EK13 to EK15)
for case_id, query in [
    ("EK1", "MATCH (a)-[:KNOWS]->(a) RETURN a.name AS name"),
    ("EK2", "MATCH (a:Person)-[:KNOWS]->(a:Person) RETURN a.name AS name"),
    ("EK3", "MATCH (a {name: 'Gus'})-[:KNOWS]->(a) RETURN a.name AS name"),
    ("EK4", "MATCH (a) WHERE EXISTS { MATCH (a)-[:KNOWS]->(a) } RETURN a.name AS name"),
    ("EK5", "MATCH (a:Person) OPTIONAL MATCH (a)-[r:KNOWS]->(a) RETURN a.name AS name, r.since AS since"),
]:
    case(case_id, query, BOTH, "loops")
case("EK6", "MATCH (a {name: $n})-[:KNOWS]->(a) RETURN a.name AS name", BOTH, "loops", params={"n": "Mia"})
for case_id, query, languages in [
    ("EK7", "MATCH (a)-[:KNOWS]->(b)-[:KNOWS]->(a) RETURN a.name AS a, b.name AS b", GQL),
    ("EK8", "MATCH (a)-[:KNOWS]->(b)-[:KNOWS]->(a) RETURN a.name AS a, b.name AS b", CYPHER),
    ("EK9", "MATCH (a)-[e:KNOWS]->(b)-[e:KNOWS]->(c) RETURN a.name AS a, c.name AS c", GQL),
    ("EK10", "MATCH (a)-[e:KNOWS]->(b)-[e:KNOWS]->(c) RETURN a.name AS a, c.name AS c", CYPHER),
    ("EK11", "MATCH (a)-[:KNOWS]->{1,3}(a) RETURN a.name AS name, count(*) AS c", GQL),
    ("EK12", "MATCH (a)-[:KNOWS*1..3]->(a) RETURN a.name AS name, count(*) AS c", CYPHER),
    ("EK13", "SELECT * FROM GRAPH_TABLE (MATCH (a)-[:KNOWS]->(a) COLUMNS (a.name AS name))", SQL),
    ("EK14", "SELECT * FROM GRAPH_TABLE (MATCH (a)-[e:KNOWS]->(b)-[e:KNOWS]->(c) COLUMNS (a.name AS a, c.name AS c))", SQL),
    ("EK15", "SELECT name, count(*) AS c FROM GRAPH_TABLE (MATCH (a)-[:KNOWS]->{1,3}(a) COLUMNS (a.name AS name)) GROUP BY name", SQL),
]:
    case(case_id, query, languages, "loops")

# EL: a procedure call as a statement among others (ISO 14.3, 9.2). Any statement follows a
#     leading CALL ... YIELD: MATCH (EL1), FILTER (EL2), ORDER BY with LIMIT (EL3), a second
#     CALL (EL4). After NEXT, a CALL reads the whole working table and its RETURN gives only
#     what it names (EL5, EL6). INTERSECT and EXCEPT inside CALL { } yield their columns as UNION
#     does (EL7 to EL9), and for nodes (EL10, EL11). The leading form answers as in Cypher
#     (EL12); a RETURN after NEXT renames (EL13); LIMIT after a CALL takes a parameter, in GQL
#     (EL14) and SQL/PGQ (EL15). Each was a syntax error, a wrong answer or an undefined
#     variable in 0.6.1.
for case_id, query in [
    ("EL1", "CALL grafeo.labels() YIELD label MATCH (p:Person) RETURN label, count(p) AS c"),
    ("EL2", "CALL grafeo.pagerank() YIELD node_id, score FILTER score > 0 RETURN count(*) AS c"),
    ("EL4", "CALL grafeo.labels() YIELD label CALL grafeo.relationshipTypes() YIELD relationshipType RETURN count(*) AS c"),
    ("EL5", "UNWIND [1, 2] AS x RETURN x NEXT CALL grafeo.labels() YIELD label RETURN count(label) AS c"),
    ("EL6", "UNWIND [1, 2] AS x RETURN x NEXT CALL grafeo.labels() YIELD label RETURN label"),
    ("EL7", "CALL { MATCH (p:Person) RETURN p.name AS a INTERSECT MATCH (p:Person {name: 'Alix'}) RETURN p.name AS a } RETURN a"),
    ("EL8", "CALL { MATCH (p:Person) RETURN p.name AS a EXCEPT MATCH (p:Person {name: 'Alix'}) RETURN p.name AS a } RETURN a"),
    ("EL9", "CALL { MATCH (p:Person) RETURN p.name AS a UNION MATCH (p:Person {name: 'Alix'}) RETURN p.name AS a } RETURN a"),
]:
    case(case_id, query, GQL)
case("EL3", "CALL grafeo.labels() YIELD label ORDER BY label LIMIT 1 RETURN label", GQL, ordered=True)
case("EL10", "CALL { MATCH (a:Person) RETURN a AS x INTERSECT MATCH (a:Person)-[:KNOWS]->() RETURN a AS x } RETURN x.name AS n", GQL)
case("EL11", "CALL { MATCH (a:Person) RETURN a AS x EXCEPT MATCH (a:Person)-[:KNOWS]->() RETURN a AS x } RETURN x.name AS n", GQL)
case("EL12", "CALL db.labels() YIELD label MATCH (p:Person) RETURN count(*) AS c", BOTH)
case("EL13", "UNWIND [1, 2] AS x RETURN x NEXT CALL grafeo.labels() YIELD label RETURN label AS t", GQL)
ordered("EL14", "CALL grafeo.labels() YIELD label RETURN label ORDER BY label LIMIT $k", GQL, params={"k": 1})
ordered("EL15", "CALL grafeo.pagerank() YIELD node_id, score ORDER BY score DESC LIMIT $n", SQL, params={"n": 1})

# EM: a property map is a list of equalities (ISO 16.3 SR 21 h iii), so a literal NULL in it is
#     unknown and finds nothing, in GQL and Cypher (EM1, EM2: a node and an edge) and SQL/PGQ
#     (EM3). In 0.6.1 it found the elements without the key (Jules and Mia; every KNOWS edge).
case("EM1", "MATCH (n:Person {w: NULL}) RETURN n.name AS n", BOTH)
case("EM2", "MATCH (a)-[e:KNOWS {years: NULL}]->(b) RETURN a.name AS a", BOTH)
case("EM3", "SELECT n FROM GRAPH_TABLE (MATCH (p:Person {w: NULL}) COLUMNS (p.name AS n))", SQL)

# EN: a MERGE with a null entry matches what it inserted (an insert stores no null), so running
#     it again finds the path: a null literal (EN1, EN2), a null parameter in GQL (EN3) and in
#     Cypher (EN4), on an edge between bound nodes (EN5, EN6). In corpus order, on a fixture of
#     its own; EN7 and EN8 count what they made: one city, one country, one edge of each type.
#     In 0.6.1 a null parameter inserted the path again. Since 0.6.5 a null in the pattern is an
#     error, so EN1 to EN4 fail and the rest finds nothing; EN9 is a row without its key before a
#     SET, EN10 the statement that leaves it out, EN11 what they wrote.
for case_id, query, languages, params in [
    ("EN1", "MERGE (a:City {name: 'Amsterdam', code: null})-[:LOCATED_IN]->(c:Country {name: 'NL'})", GQL, None),
    ("EN2", "MERGE (a:City {name: 'Amsterdam', code: null})-[:LOCATED_IN]->(c:Country {name: 'NL'})", GQL, None),
    ("EN3", "MERGE (a:City {name: 'Amsterdam', code: $c})-[:LOCATED_IN]->(c:Country {name: 'NL'})", GQL, {"c": None}),
    ("EN4", "MERGE (a:City {name: 'Amsterdam', code: $c})-[:LOCATED_IN]->(c:Country {name: 'NL'})", CYPHER, {"c": None}),
    ("EN5", "MATCH (a:City {name: 'Amsterdam'}), (b:Country {name: 'NL'}) MERGE (a)-[:VISITED {since: $c}]->(b)", GQL, {"c": None}),
    ("EN6", "MATCH (a:City {name: 'Amsterdam'}), (b:Country {name: 'NL'}) MERGE (a)-[:VISITED {since: $c}]->(b)", CYPHER, {"c": None}),
    ("EN7", "MATCH (n) RETURN labels(n) AS l, count(n) AS c", GQL, None),
    ("EN8", "MATCH ()-[e]->() RETURN type(e) AS t, count(e) AS c", GQL, None),
    ("EN9", "UNWIND [{k: 'x', v: 1}, {k: null, v: 2}] AS r MERGE (q:Q {key: r.k}) SET q.v = r.v", BOTH, None),
    ("EN10", "UNWIND [{k: 'x', v: 1}, {k: null, v: 2}] AS r WITH r WHERE r.k IS NOT NULL MERGE (q:Q {key: r.k}) SET q.v = r.v RETURN q.v AS v", BOTH, None),
    ("EN11", "MATCH (q:Q) RETURN q.key AS k, q.v AS v ORDER BY v", BOTH, None),
]:
    case(case_id, query, languages, "merge_nulls", params=params)

# EO: a GQL DATETIME literal with a time zone displacement is a zoned datetime that keeps it
#     (ISO/IEC 39075 21.2 SR 65), `Z` as +00:00 (EO1 to EO3); one without stays local (EO4), and
#     a zoned literal equals a local datetime at the same UTC instant without a session time
#     zone (EO5). In 0.6.1 the literal became the UTC time without its offset.
for case_id, query in [
    ("EO1", "RETURN DATETIME '2024-01-01T10:00:00+01:00' AS d"),
    ("EO2", "RETURN DATETIME '2024-01-01T10:00:00Z' AS d"),
    ("EO3", "RETURN hour(DATETIME '2024-03-15T00:30:00+01:00') AS h, DATETIME '2024-03-15T00:30:00+01:00' IS TYPED ZONED DATETIME AS zoned"),
    ("EO4", "RETURN DATETIME '2024-01-01T10:00:00' AS d"),
    ("EO5", "RETURN DATETIME '2024-01-01T10:00:00Z' = datetime('2024-01-01T10:00:00') AS same"),
]:
    case(case_id, query, GQL)

# EP: the 0.6.3 fixes. A SPARQL MINUS after another MINUS, after VALUES or after a sub-SELECT
#     with DISTINCT, ORDER BY (with LIMIT, OFFSET or alone), GROUP BY, a renamed variable or an
#     aggregate's alias removes its solutions (EP1 to EP10; 0.6.2 skipped it). CLEAR GRAPH of a
#     missing graph fails unless SILENT, as DROP GRAPH does (EP11 to EP14; 0.6.2 accepted it).
#     A path search over its budget fails with GRAFEO-S001 naming the budget, in GQL, Cypher and
#     SPARQL (EP15 to EP18; the shortest paths are ALL SHORTEST, which keeps the paths it finds;
#     0.6.2 has no budget setting and answers). A SPARQL full sort over the per-query memory
#     limit fails with GRAFEO-S001, a top-k under it answers (EP19 to EP21; 0.6.2 sorted past
#     the limit). SHOW INDEXES lists the current graph's indexes, and a DROP INDEX in another
#     graph keeps this graph's index of that name (EP22). A standalone type a graph type lists
#     stays in force in the default graph (EP23 to EP25; 0.6.2 let writes of the wrong type in,
#     #764).
for case_id, query in [
    ("EP1", 'SELECT ?n WHERE { ?s ex:name ?n MINUS { ?s ex:flag "yes" } MINUS { ?s ex:banned "yes" } }'),
    ("EP2", 'SELECT ?n WHERE { ?s ex:name ?n MINUS { ?s ex:flag "yes" } MINUS { ?s ex:banned "yes" } MINUS { ?s ex:left "yes" } }'),
    ("EP3", 'SELECT ?s WHERE { VALUES ?s { ex:alix ex:mia } MINUS { ?s ex:flag "yes" } }'),
    ("EP4", 'SELECT ?s WHERE { { SELECT DISTINCT ?s WHERE { ?s ex:name ?n } } MINUS { ?s ex:flag "yes" } }'),
    ("EP5", 'SELECT ?s WHERE { { SELECT ?s WHERE { ?s ex:name ?n } ORDER BY ?s LIMIT 3 } MINUS { ?s ex:flag "yes" } }'),
    ("EP6", 'SELECT ?s WHERE { { SELECT ?s WHERE { ?s ex:name ?n } ORDER BY ?s OFFSET 1 } MINUS { ?s ex:banned "yes" } }'),
    ("EP7", 'SELECT ?s WHERE { { SELECT ?s WHERE { ?s ex:name ?n } ORDER BY ?s } MINUS { ?s ex:flag "yes" } }'),
    ("EP8", 'SELECT ?s ?c WHERE { { SELECT ?s (COUNT(?n) AS ?c) WHERE { ?s ex:name ?n } GROUP BY ?s } MINUS { ?s ex:flag "yes" } }'),
    ("EP9", 'SELECT ?s WHERE { { SELECT (?x AS ?s) WHERE { ?x ex:name ?n } } MINUS { ?s ex:flag "yes" } }'),
    ("EP10", "SELECT ?c WHERE { { SELECT (COUNT(*) AS ?c) WHERE { ?s ex:name ?n } } MINUS { VALUES ?c { 5 } } }"),
]:
    case(case_id, RDF_PREFIXES + query, SPARQL, "rdf_minus")
for case_id, query in [
    ("EP11", "CLEAR GRAPH <urn:missing>"),
    ("EP12", "CLEAR SILENT GRAPH <urn:missing>"),
    ("EP13", "DROP GRAPH <urn:missing>"),
    ("EP14", "SELECT (COUNT(*) AS ?c) WHERE { { ?s ?p ?o } UNION { GRAPH ?g { ?s ?p ?o } } }"),
]:
    case(case_id, query, SPARQL, "rdf_clear")
case("EP15", "MATCH (s:Star)-[:E*1..2]->(t) RETURN t.n AS n", BOTH, "path_budget")
case("EP16", "MATCH p = ALL SHORTEST (s:Star)-[:E]->+(t:Leaf {n: 3}) RETURN length(p) AS l", GQL, "path_budget")
case("EP17", "MATCH p = allShortestPaths((s:Star)-[:E*]->(t:Leaf {n: 3})) RETURN length(p) AS l", CYPHER, "path_budget")
case("EP18", "SELECT ?o WHERE { <urn:a> <urn:q>+ ?o }", SPARQL, "rdf_path_budget")
ordered("EP19", "SELECT ?v WHERE { ?s <urn:v> ?v } ORDER BY ?v OFFSET 19995", SPARQL, "rdf_sort_limit")
ordered("EP20", "SELECT ?v WHERE { ?s <urn:v> ?v } ORDER BY ?v LIMIT 5", SPARQL, "rdf_sort_limit")
case("EP21", "SELECT (COUNT(*) AS ?c) WHERE { ?s <urn:v> ?v }", SPARQL, "rdf_sort_limit")
case("EP22", "SHOW INDEXES", GQL, "index_graphs")
for case_id, query in [
    ("EP23", "MATCH (n:A {k: 1}) SET n.h = 'y'"),
    ("EP24", "INSERT (:A {k: 3, h: 'z'})"),
    ("EP25", "MATCH (n:A) RETURN n.k AS k, n.h AS h"),
]:
    case(case_id, query, GQL, "listed_type")
# An unbounded quantifier needs a path mode or a selector in GQL (0.6.4, ISO/IEC 39075 16.4 SR 14):
#     with TRAIL, Cypher's semantics, GQL answers as Cypher's BJ3 does (EP26); without one GQL
#     refuses it with 42001 before it runs (EP27; 0.6.3 walked, and failed with GRAFEO-S001 at
#     the path search budget)
case("EP26", "MATCH TRAIL (g:Person {name: 'Gus'})-[:KNOWS*]->(c) RETURN c.name AS c", GQL, "social")
case("EP27", "MATCH (g:Person {name: 'Gus'})-[:KNOWS*]->(c) RETURN c.name AS c", GQL, "social")
# ANY SHORTEST and shortestPath count the nodes they visit against the path search budget (0.6.4):
#     over it they fail with GRAFEO-S001 naming the budget (EP28, EP29; 0.6.3 counted only the
#     paths they kept, and answered)
case("EP28", "MATCH p = ANY SHORTEST (s:Star)-[:E]->+(t:Leaf {n: 3}) RETURN length(p) AS l", GQL, "path_budget")
case("EP29", "MATCH p = shortestPath((s:Star)-[:E*]->(t:Leaf {n: 3})) RETURN length(p) AS l", CYPHER, "path_budget")

# EQ: CREATE OR REPLACE GRAPH (ISO 12.4) replaces a graph in one change (it was a syntax error):
#     the replaced graph is empty (EQ5); EQ6 is cleanup, returning the session to the default graph
#     for the cases after it
for case_id, query in [
    ("EQ1", "CREATE GRAPH replaced"),
    ("EQ2", "USE GRAPH replaced"),
    ("EQ3", "INSERT (:Person {name: 'Beatrix'})"),
    ("EQ4", "CREATE OR REPLACE GRAPH replaced"),
    ("EQ5", "MATCH (n) RETURN count(n) AS c"),
    ("EQ6", "USE GRAPH default"),
]:
    case(case_id, query, GQL, "graph_replace")

# ER: a node or edge in a value an expression builds is the node or edge (0.6.4); in 0.6.3 these
#     gave its id: a list comprehension's items, indexed and unwound (ER1 to ER3), a CASE (ER4),
#     coalesce (ER5), the item `+` adds to a list (ER6) and what reduce collects (ER7); and with
#     GQL's list concatenation `||`, a list of nodes (ER8), a list of mixed items (ER9), a chain
#     (ER10), joins nested on both sides (ER11) and a side of mixed items (ER12); a node joined to
#     a string with `||` is refused (ER13)
case("ER1", "MATCH p = (a:Person {name: 'Alix'})-[:LIVES_IN]->(c) RETURN [x IN nodes(p) | x][0] AS m")
case("ER2", "MATCH (a:Person {name: 'Gus'}) WITH collect(a) AS l RETURN [x IN l | x] AS m")
case("ER3", "MATCH p = (a:Person {name: 'Mia'})-[:LIVES_IN]->(c) UNWIND [x IN relationships(p) | x] AS y RETURN y")
case("ER4", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN CASE WHEN a.age > 100 THEN a ELSE c END AS m")
case("ER5", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN coalesce(null, r) AS m")
case("ER6", "MATCH p = (a:Person {name: 'Gus'})-[:LIVES_IN]->(c) RETURN nodes(p) + [a] AS m", CYPHER)
case("ER7", "MATCH p = (a:Person {name: 'Gus'})-[:LIVES_IN]->(c) RETURN reduce(acc = [], x IN nodes(p) | acc + [x]) AS m", CYPHER)
case("ER8", "MATCH p = (a:Person {name: 'Gus'})-[:LIVES_IN]->(c) RETURN nodes(p) || [a] AS m")
case("ER9", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN [a] || [1] AS m")
case("ER10", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN [a] || [1] || [r] AS m")
case("ER11", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN ([a] || [1]) || ([2] || [r]) AS m")
case("ER12", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN [a, 1] || [c] AS m")
case("ER13", "MATCH (a:Person {name: 'Alix'}) RETURN a || 'x' AS v")

# ES: null as openCypher and GQL's three-valued logic give it (0.6.4): a quantifier over a list with
#     a null item is null where that item could decide it (ES1 to ES4), a slice with a null bound is
#     null (ES5), nothing is IN an empty list (ES6, and ES11 for an absent property), nodes() of
#     null is null (ES7), and a SET, REMOVE or DELETE of a null target is a no-op for its row
#     (ES8 to ES10; they failed)
case("ES1", "RETURN all(x IN [1, null, 3] WHERE x > 0) AS r")
case("ES2", "RETURN any(x IN [-1, null] WHERE x > 0) AS r")
case("ES3", "RETURN none(x IN [-1, null] WHERE x > 0) AS r")
case("ES4", "RETURN single(x IN [1, null] WHERE x > 0) AS r")
case("ES5", "RETURN [1, 2, 3][null..2] AS r")
case("ES6", "RETURN null IN [] AS r")
case("ES7", "RETURN nodes(null) AS r", CYPHER)
case("ES8", "OPTIONAL MATCH (a:Robot) SET a.num = 42 RETURN a", BOTH, "writes")
case("ES9", "OPTIONAL MATCH (a:Robot) REMOVE a:Person RETURN a", BOTH, "writes")
case("ES10", "OPTIONAL MATCH (a:Robot) DETACH DELETE a RETURN a", BOTH, "writes")
case("ES11", "MATCH (a:Person {name: 'Alix'}) RETURN a.missing IN [] AS r, NOT a.missing IN [] AS s")

# ET: an aggregating RETURN with no alias gives its nodes and edges as nodes and edges (0.6.4); in
#     0.6.3 they came back as ids: a node group key (ET1, ET2), an edge one (ET3), collect() of
#     nodes (ET4, ET5)
case("ET1", "MATCH (a:Person) RETURN a, count(a)")
case("ET2", "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(c) RETURN a, collect(c)")
case("ET3", "MATCH (a:Person)-[r:KNOWS]->(b) RETURN r, count(*)")
case("ET4", "MATCH (c:City) RETURN collect(c)")
case("ET5", "MATCH (c:City) RETURN count(c), collect(c)")

# EU: Cypher's ^ is left associative (EU1, EU2; 0.6.4, it was read right to left), and SET x = e
#     and SET x += e copy a node's or relationship's properties (EU3 to EU6; they set nothing)
case("EU1", "RETURN 2 ^ 3 ^ 2 AS r", CYPHER)
case("EU2", "RETURN 4 ^ (3 * 2) ^ 3 AS r", CYPHER)
for case_id, query in [
    ("EU3", "INSERT (:Robot {name: 'R1', n: 1})-[:BUILT {w: 7}]->(:Robot {name: 'R2'})"),
    ("EU4", "MATCH (a:Robot {name: 'R1'})-[r:BUILT]->() SET r = a"),
    ("EU5", "MATCH (a:Robot {name: 'R1'})-[r:BUILT]->(b) SET b += r"),
    ("EU6", "MATCH (a:Robot)-[r:BUILT]->(b) RETURN properties(r) AS r, properties(b) AS b"),
]:
    case(case_id, query, GQL, "writes")

# EV: a stored procedure is called by its whole name (0.6.4; a dotted name was looked up by its last
#     part, EV2), its arguments are checked against the parameter types (EV3), and one that returns
#     nothing keeps each row of the query that calls it (EV5, a plain name so 0.6.3 finds it too; the
#     rows were dropped)
for case_id, query in [
    ("EV1", "CREATE PROCEDURE `test.one`(in INT64) RETURNS (x INT64) AS { RETURN $in AS x }"),
    ("EV2", "CALL test.one(1) YIELD x RETURN x"),
    ("EV3", "CALL test.one(true) YIELD x RETURN x"),
    ("EV4", "CREATE PROCEDURE `nothing`() RETURNS () AS { UNWIND [] AS r FINISH }"),
]:
    case(case_id, query, GQL, "writes")
case("EV5", "UNWIND [1, 2, 3] AS i CALL nothing() RETURN count(i) AS c", CYPHER, "writes")

# EW: the WHERE of a Cypher WITH reads the variables bound before the WITH (0.6.4; it failed with an
#     undefined variable), also beside an ORDER BY (EW3) and after an OPTIONAL MATCH (EW4); a
#     parameter may be named by a number (EW5); a pattern comprehension in the WHERE reads the row's
#     variable (EW6), an EXISTS inside a list predicate does too (EW8), and in a CALL body the WITH keeps the imports
#     (EW7)
case("EW1", "MATCH (a:Person) WITH a.name AS name WHERE a.age > 30 RETURN name", CYPHER)
case("EW2", "MATCH (a:Person) WITH a.name AS name WHERE name = 'Mia' OR a.age = 40 RETURN name", CYPHER)
ordered("EW3", "MATCH (a:Person) WITH a.name AS name WHERE a.age > 26 ORDER BY a.age DESC RETURN name", CYPHER)
case("EW4", "MATCH (p:Person) OPTIONAL MATCH (p)-[r:LIVES_IN]->() WITH p WHERE r IS NULL RETURN p.name AS name", CYPHER)
case("EW5", "MATCH (a:Person) WITH a WHERE a.age = $1 RETURN a.name AS name", CYPHER, params={"1": 25})
case("EW6", "MATCH (a:Person) WITH a.name AS name WHERE size([(a)-[:LIVES_IN]->() | 1]) > 0 RETURN name", CYPHER)
case("EW7", "MATCH (p:Person {name: 'Alix'}) CALL { WITH p MATCH (p)-[:LIVES_IN]->(c) WITH c.name AS city WHERE c.name IS NOT NULL MATCH (p)-[:LIVES_IN]->(d) RETURN city, d.name AS d } RETURN city, d", CYPHER)
case("EW8", "MATCH (a:Person) WITH a.name AS name WHERE any(x IN [1] WHERE EXISTS { (a)-[:LIVES_IN]->() }) RETURN name", CYPHER)

# EX: the percentile of percentileDisc and percentileCont is a literal, a parameter or an expression
#     of them, from 0 to 1 (0.6.4): a parameter was read as 0.5 (EX1, EX2) and a literal outside
#     0 to 1 was moved to its end (EX3, now 22003)
case("EX1", "MATCH (a:Person) RETURN percentileDisc(a.age, $p) AS p", CYPHER, params={"p": 0.0})
case("EX2", "MATCH (a:Person) RETURN percentile_cont(a.age, $p) AS p", GQL, params={"p": 1.0})
case("EX3", "MATCH (a:Person) RETURN percentileDisc(a.age, 1.5) AS p", CYPHER)

# EY: a pattern comprehension has one item per match, a null projection among them (0.6.4; a match
#     whose projection was null was dropped)
case("EY1", "MATCH (a:Person {name: 'Alix'}) RETURN [(a)-[:LIVES_IN]->(c) | c.missing] AS l", CYPHER)

# EZ: a GQL ^ chain without parentheses is a syntax error naming POWER (0.6.4; it was read from the
#     right), a single ^ and POWER work as before
case("EZ1", "RETURN 2 ^ 3 ^ 2 AS r", GQL)
case("EZ2", "RETURN (2 ^ 3) ^ 2 AS r, POWER(2, POWER(3, 2)) AS s", GQL)

# FA: SET of all properties with a value that is neither a map nor null raises invalid value type
#     (22G12, 0.6.4; it succeeded and set nothing), in GQL and Cypher, on the robot EU3 inserts
case("FA1", "MATCH (r:Robot {name: 'R1'}) SET r += 5 RETURN r.name AS n", CYPHER, "writes")
case("FA2", "MATCH (r:Robot {name: 'R1'}) SET r = 'x' RETURN r.name AS n", GQL, "writes")

# FB: a RETURN column whose parts are of different kinds gives each row the part it took: a node
#     where it took the node (0.6.4; it gave the node's id), a plain value where it took that
case("FB1", "MATCH (p:Person) RETURN p.name AS k, CASE WHEN p.age > 30 THEN p ELSE p.age END AS v", BOTH)
case("FB2", "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(c) RETURN p.name AS k, coalesce(c, p.age) AS v", BOTH)
case("FB3", "MATCH (p:Person) RETURN p.name AS k, [p, p.age][p.age % 2] AS v", BOTH)

# FC: a LIMIT before another stage keeps the rows it stopped with (0.6.4; in GQL a LIMIT that
#     reached its count in the same chunk handed on nothing, so a DISTINCT (FC1, FC2), a grouping
#     with a key (FC3), a WHERE (FC4) or an ORDER BY (FC5) after it saw no rows)
case("FC1", "MATCH (n:Person) WITH n.age > 0 AS adult LIMIT 3 RETURN DISTINCT adult", BOTH)
case("FC2", "MATCH (n:Person) WITH n.age AS a LIMIT 3 RETURN DISTINCT a", BOTH)
case("FC3", "MATCH (n:Person) WITH n.age AS a LIMIT 3 RETURN a, count(*) AS c", BOTH)
case("FC4", "MATCH (n:Person) WITH n.age AS a LIMIT 3 WHERE a >= 0 RETURN a", BOTH)
ordered("FC5", "MATCH (n:Person) WITH n.age AS a LIMIT 3 RETURN a ORDER BY a", BOTH)

# FD: a selective path pattern over several edge patterns selects whole paths per pair of
#     endpoints, fixed edges counted in the length (0.6.4; it was refused, GRAFEO-Q004)
case("FD1", "MATCH p = ANY SHORTEST (a:Person {name: 'Vincent'})-[:KNOWS]->*(b:Person)-[:LIVES_IN]->(c:City) RETURN b.name AS b, c.name AS c, length(p) AS len", GQL)
case("FD2", "MATCH p = ALL SHORTEST (a:Person)-[:KNOWS]->{1,2}(b)-[l:LIVES_IN]->(c) RETURN a.name AS a, c.name AS c, l.years AS y, length(p) AS len", GQL)

# FE: a SQL/PGQ comparison of two values of two kinds raises 22G04, so the optimizer moves
#     none to rows the written statement never compares. The odd person 'x' knows person 3
#     and lies on no square: FD1 gives the rows its GQL twin FD2 gives, where moving
#     `b.id < d.id` under the intersection met 'x' and raised (0.6.4 development builds).
case("FE1", "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {n: 3})-[:KNOWS]-(b:Person)-[:FOLLOWS]-(c:Person)-[:FOLLOWS]-(d:Person)-[:KNOWS]-(a) WHERE b.id < d.id AND c.n <> 3 COLUMNS (b.id AS b, c.id AS c, d.id AS d))", SQL, "string_id_square")
case("FE2", "MATCH (a:Person {n: 3})-[:KNOWS]-(b:Person)-[:FOLLOWS]-(c:Person)-[:FOLLOWS]-(d:Person)-[:KNOWS]-(a) WHERE b.id < d.id AND c.n <> 3 RETURN b.id AS b, c.id AS c, d.id AS d", GQL, "string_id_square")

# FF: SPARQL triangles and 4-cycles through a person, in graph-bench's text: an alternative path
#     with both ends bound is ordered as the patterns it is made of (0.6.4: it was costed as every
#     KNOWS triple and joined last), with the same rows
for case_id, query in [
    ("FF1", "SELECT ?bid ?cid WHERE { VALUES ?personId { \"p0\" } ?a a v:Person ; v:id ?personId ; (v:KNOWS|^v:KNOWS) ?b . ?b a v:Person ; v:id ?bid ; (v:KNOWS|^v:KNOWS) ?c . ?c a v:Person ; v:id ?cid ; (v:KNOWS|^v:KNOWS) ?a . FILTER(?bid < ?cid) }"),
    ("FF2", "SELECT (COUNT(*) AS ?triangles) WHERE { VALUES ?personId { \"p3\" } ?a a v:Person ; v:id ?personId ; (v:KNOWS|^v:KNOWS) ?b . ?b a v:Person ; v:id ?bid ; (v:KNOWS|^v:KNOWS) ?c . ?c a v:Person ; v:id ?cid ; (v:KNOWS|^v:KNOWS) ?a . FILTER(?bid < ?cid) }"),
    ("FF3", "SELECT (COUNT(*) AS ?cycles) WHERE { VALUES ?personId { \"p0\" } ?a a v:Person ; v:id ?personId ; (v:KNOWS|^v:KNOWS) ?b . ?b a v:Person ; v:id ?bid ; (v:KNOWS|^v:KNOWS) ?c . ?c a v:Person ; v:id ?cid ; (v:KNOWS|^v:KNOWS) ?d . ?d a v:Person ; v:id ?did ; (v:KNOWS|^v:KNOWS) ?a . FILTER(?bid < ?did && ?cid != ?personId) }"),
]:
    case(case_id, "PREFIX v: <http://graph-bench.example/v/> " + query, SPARQL, "rdf_cycles")

# FF4, FF5: the 4-cycle split in two halves at the person opposite the bound one (0.6.4): a
#     repeated VALUES row multiplies its rows once, and a cycle in a named graph splits there too
ordered(
    "FF4",
    "PREFIX v: <http://graph-bench.example/v/> SELECT ?b ?c ?d WHERE { VALUES ?personId { \"p0\" \"p0\" } ?a a v:Person ; v:id ?personId ; (v:KNOWS|^v:KNOWS) ?b . ?b a v:Person ; v:id ?bid ; (v:KNOWS|^v:KNOWS) ?c . ?c a v:Person ; v:id ?cid ; (v:KNOWS|^v:KNOWS) ?d . ?d a v:Person ; v:id ?did ; (v:KNOWS|^v:KNOWS) ?a . } ORDER BY ?b ?c ?d",
    SPARQL,
    "rdf_cycles",
)
case(
    "FF5",
    "PREFIX v: <http://graph-bench.example/v/> SELECT (COUNT(*) AS ?cycles) WHERE { GRAPH <urn:g> { VALUES ?personId { \"p3\" } ?a a v:Person ; v:id ?personId ; (v:KNOWS|^v:KNOWS) ?b . ?b a v:Person ; v:id ?bid ; (v:KNOWS|^v:KNOWS) ?c . ?c a v:Person ; v:id ?cid ; (v:KNOWS|^v:KNOWS) ?d . ?d a v:Person ; v:id ?did ; (v:KNOWS|^v:KNOWS) ?a . FILTER(?bid < ?did && ?cid != ?personId) } }",
    SPARQL,
    "rdf_cycles_in_a_graph",
)

# FG: a LIMIT above 65,535 over a grouped or a sorted result of more than 65,535 rows returns its
#     rows (0.6.4). FG1 guards the grouped path past 65,535 rows and counts its rows, as which
#     groups a LIMIT keeps is not fixed. FG2, the sorted form, failed in 0.6.3.
case("FG1", "UNWIND range(1, 100000) AS i WITH i % 90000 AS k, count(*) AS c LIMIT 70000 RETURN count(*) AS n", GQL)
ordered("FG2", "UNWIND range(1, 200000) AS i WITH i % 100000 AS k ORDER BY k RETURN k LIMIT 70000", GQL)

# FH: a sort under SKIP spills past the query memory limit and answers, as one without SKIP
#     does (0.6.4; it failed with GRAFEO-S001, the skip kept the sort from spilling)
ordered("FH1", "UNWIND range(1, 200000) AS i RETURN i ORDER BY i DESC SKIP 199995", GQL, "sort_spill")
ordered("FH2", "UNWIND range(1, 200000) AS i RETURN i ORDER BY i DESC SKIP 199990 LIMIT 5", GQL, "sort_spill")
# FH3, FH4: SKIP over a grouping or a DISTINCT without ORDER BY runs after it in the pipeline
#     (0.6.4); the rows it drops follow the order they come in, compared in that order here
ordered("FH3", "UNWIND range(1, 1000) AS i RETURN i % 7 AS k, count(*) AS c SKIP 2", GQL, "sort_spill")
ordered("FH4", "UNWIND range(1, 1000) AS i RETURN DISTINCT i % 7 AS k SKIP 2", GQL, "sort_spill")

# FI: GQL's `||` of a string with a value of another kind raises 22G12 (0.6.4; 0.6.3 wrote the value
#     as text): a number (FI1), a boolean (FI2), a temporal value (FI3), a record (FI4), a list (FI5)
case("FI1", "MATCH (a:Person {name: 'Alix'}) RETURN a.name || a.age AS v", GQL)
case("FI2", "RETURN 'Alix ' || true AS v", GQL)
case("FI3", "RETURN 'on ' || date('2026-11-29') AS v", GQL)
case("FI4", "RETURN 'Alix: ' || {city: 'Amsterdam'} AS v", GQL)
case("FI5", "RETURN 'Alix' || [' and ', 'Gus'] AS v", GQL)

# FJ: a SPARQL HAVING without a GROUP BY or an aggregate in the SELECT makes the solutions one group
#     (18.2.4.1), kept when the HAVING holds (0.6.4; it was ignored, a row per solution): it holds
#     (FJ1), it does not (FJ2), over no solutions (FJ3), and in a CONSTRUCT (FJ4)
case("FJ1", RDF_PREFIXES + "SELECT (1 AS ?one) WHERE { ?s ex:age ?a } HAVING (COUNT(*) > 2)", SPARQL, "rdf")
case("FJ2", RDF_PREFIXES + "SELECT (1 AS ?one) WHERE { ?s ex:age ?a } HAVING (COUNT(*) > 3)", SPARQL, "rdf")
case("FJ3", RDF_PREFIXES + "SELECT (1 AS ?one) WHERE { ?s ex:none ?a } HAVING (COUNT(*) = 0)", SPARQL, "rdf")
case("FJ4", RDF_PREFIXES + "CONSTRUCT { ex:people ex:many true } WHERE { ?s ex:age ?a } HAVING (COUNT(*) > 2)", SPARQL, "rdf")

# FK: a SPARQL query that groups projects only its group keys, aggregates and expressions over them
#     (11.4, 18.2.4.1); another variable is refused (0.6.4; it answered unbound, or its column was
#     dropped): beside a HAVING alone (FK1), beside an aggregate (FK2), beside a group key (FK3), in
#     an expression (FK4), with SELECT * (FK5); a group key beside an aggregate still runs (FK6)
case("FK1", RDF_PREFIXES + "SELECT ?s WHERE { ?s ex:age ?a } HAVING (COUNT(*) > 2)", SPARQL, "rdf")
case("FK2", RDF_PREFIXES + "SELECT ?s (COUNT(*) AS ?c) WHERE { ?s ex:age ?a }", SPARQL, "rdf")
case("FK3", RDF_PREFIXES + "SELECT ?a ?s WHERE { ?s ex:age ?a } GROUP BY ?a", SPARQL, "rdf")
case("FK4", RDF_PREFIXES + "SELECT ?a (STR(?s) AS ?text) WHERE { ?s ex:age ?a } GROUP BY ?a", SPARQL, "rdf")
case("FK5", RDF_PREFIXES + "SELECT * WHERE { ?s ex:age ?a } GROUP BY ?a", SPARQL, "rdf")
case("FK6", RDF_PREFIXES + "SELECT ?a (COUNT(?s) AS ?n) WHERE { ?s ex:age ?a } GROUP BY ?a", SPARQL, "rdf")

# FL: Gremlin path() lists every vertex and traversed edge in order (0.6.4; it gave the last vertex):
#     through an edge (FL1), two hops (FL2); select() applies its by() modulators to its keys in
#     turn (0.6.4; it returned whole elements): one for every key (FL3), one per key (FL4)
case("FL1", "g.V().has('name', 'Alix').outE('KNOWS').inV().path()", GREMLIN)
case("FL2", "g.V().has('name', 'Alix').out('KNOWS').out('KNOWS').path()", GREMLIN)
case("FL3", "g.V().has('name', 'Alix').as('a').out('KNOWS').as('b').select('a', 'b').by('name')", GREMLIN)
case("FL4", "g.V().has('name', 'Alix').as('a').out('KNOWS').as('b').select('a', 'b').by('name').by('age')", GREMLIN)
# FL5: path().by() applies its modulators to the path's elements in turn (0.6.4)
case("FL5", "g.V().has('name', 'Alix').outE('KNOWS').inV().path().by('name').by(label)", GREMLIN)
# FL6 to FL8: an item of a list of nodes and edges keeps its kind after unfold() or UNWIND (0.6.4;
#     a property read took the node or edge with the same id), also through DISTINCT and a sort (FL8):
#     node `w` values are 100 and up, edge ones below 100
case("FL6", "g.V().has('name', 'Alix').outE('KNOWS').inV().path().unfold().values('w')", GREMLIN)
case("FL7", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x RETURN x.w AS w, x.name AS name")
ordered("FL8", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b, r] AS x WITH DISTINCT x RETURN x.w AS w ORDER BY w")
# FL9 to FL11: a pattern starts from a node item of such a list (0.6.4; an OPTIONAL MATCH from it found
#     nothing, a Gremlin vertex step after unfold() was refused), and an edge item where a node belongs
#     is refused (FL10)
ordered("FL9", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x WITH x WHERE x:Person "
     "OPTIONAL MATCH (x)-[e]->(y) RETURN x.name AS x, y.name AS y ORDER BY x, y")
case("FL10", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x WITH x WHERE type(x) = 'KNOWS' "
     "MATCH (x)-[e]->(y) RETURN y.name AS y")
case("FL11", "g.V().has('name', 'Alix').outE('KNOWS').inV().path().unfold().hasLabel('Person').out().values('name')", GREMLIN)
# FL12: a node item of such a list where an edge belongs is refused (0.6.4; it matched nothing)
case("FL12", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x WITH x WHERE x:Person "
     "MATCH (s)-[x]->(t) RETURN s.name AS s")

# FM: SAME and ALL_DIFFERENT over element variables compare the elements: a node and an edge are two
#     elements, also with equal ids (0.6.4; they compared the bare ids)
case("FM1", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) "
     "RETURN same(a, r) AS s, all_different(a, r) AS d, all_different(a, b, r) AS three, same(a, a) AS self")

# FN: a pattern comprehension starts from a row's variable of unknown kind, an UNWIND item, as a
#     MATCH does (0.6.4; it was refused as "not a node"): nodes of a collected list (FN1), the node
#     of a mixed list a label keeps (FN2); one that holds a value is refused as a MATCH is (FN3)
ordered("FN1", "MATCH (a:Person) WITH collect(a) AS l UNWIND l AS x "
     "RETURN x.name AS n, size([(x)-[:LIVES_IN]->(c) | c]) AS k ORDER BY n", CYPHER)
case("FN2", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) UNWIND [a, r, c] AS x WITH x WHERE x:Person "
     "RETURN [(x)-[:LIVES_IN]->(y) | y.name] AS m", CYPHER)
case("FN3", "WITH 1 AS x RETURN [(x)<--(y) | y] AS ys", CYPHER)

# FP: a value where a pattern needs a node or an edge is never read as an id (0.6.4; an integer
#     found node or edge 0): an UNWIND list of values is refused before it runs (FP1, FP2), a value
#     beside a node when its row is matched, as the start, the node the pattern comes back to, or
#     an edge bound again (FP3 to FP5); a null matches nothing (FP6)
case("FP1", "UNWIND [0] AS x MATCH (x)-->(y) RETURN y.name AS y")
case("FP2", "UNWIND [0] AS r MATCH ()-[r]->(y) RETURN y.name AS y")
case("FP3", "MATCH (a:Person {name: 'Alix'}) UNWIND [a, 0] AS x MATCH (x)-->(y) RETURN y.name AS y")
case("FP4", "MATCH (a:Person {name: 'Alix'})-[:KNOWS]->(b) UNWIND [b, 0] AS n MATCH (m)-->(n) "
     "RETURN m.name AS m")
case("FP5", "MATCH (:Person {name: 'Alix'})-[r:KNOWS]->() UNWIND [r, 0] AS e MATCH ()-[e]->(m) "
     "RETURN m.name AS m")
case("FP6", "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [b, null] AS n MATCH (m)-[:KNOWS]->(n) "
     "RETURN m.name AS m")

# FQ: a reserved word is a label, a relationship type, a property key and a map key as it stands
#     (0.6.4; a syntax error before, as it needed backticks)
case("FQ1", "MATCH (p:Person) WHERE NOT p:Match OPTIONAL MATCH (p)-[r:THEN|KNOWS]->(q) "
     "RETURN p.name AS n, p.when AS w, q.name AS q ORDER BY n, q", CYPHER)
case("FQ2", "RETURN {then: 1, in: [2]} AS m, {as: 3}.as AS a", CYPHER)

# FS: a node or an edge that an expression gives is read as one (`w` is 100 and up for a node, below for
#     an edge): items of a `+` or `||`, a comprehension and a CASE (FS1 to FS3), the node `reduce` picks,
#     also as the start of a pattern (FS4, FS5), an item beside an integer equal to an id (FS6); in a
#     list of a node and an edge each keeps its kind (FS7, FS8; 0.6.4). Its id is no value: a property
#     refuses a node, an edge, a list of them and a path (FS9 to FS12), a null still removes it (FS13),
#     an operator, a sign, an index and toString refuse it (FS14 to FS17), so do sum and avg (FS18, FS19),
#     and toInteger and range give null (FS20, FS21); an item of `nodes(p)` is the node (FS22 to FS24);
#     a list or a map of a node is none of an edge with the same id (FS25, FS26; 0.6.4)
case("FS1", "MATCH (a:Person {name: 'Alix'})-[:KNOWS]->(b) RETURN [x IN [a] + [b] | x.name] AS names")
case("FS2", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) UNWIND [q IN [a, c] | q] AS x "
     "RETURN labels(x) AS l, x.w AS w")
case("FS3", "MATCH (a:Person {name: 'Alix'})-[:LIVES_IN]->(c) UNWIND CASE WHEN a.age > 0 THEN [a, c] ELSE [] END AS x "
     "RETURN x.name AS name")
case("FS4", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) "
     "WITH reduce(m = b, q IN [a] | CASE WHEN q.age > m.age THEN q ELSE m END) AS x RETURN x.name AS name")
case("FS5", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) "
     "WITH reduce(m = b, q IN [a] | CASE WHEN q.age > m.age THEN q ELSE m END) AS x "
     "MATCH (x)-[:LIVES_IN]->(c) RETURN c.name AS city")
case("FS6", "MATCH (a:Person {name: 'Alix'}), (b:Person {name: 'Gus'}) RETURN [x IN [a] + [id(b)] | x.name] AS names")
case("FS7", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) RETURN [x IN [a] + [r] + [c] | x.w] AS ws")
case("FS8", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) UNWIND [q IN [a, r, c] | q] AS x RETURN x")
FS_PATH = "MATCH p = (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) "
case("FS9", FS_PATH + "SET c.p = a RETURN c.p AS v", fixture="element_writes")
case("FS10", FS_PATH + "WITH c, collect(a) AS xs SET c.p = xs RETURN c.p AS v", fixture="element_writes")
case("FS11", FS_PATH + "SET c += {p: r} RETURN c.p AS v", fixture="element_writes")
case("FS12", FS_PATH + "SET r.p = p RETURN r.p AS v", fixture="element_writes")
case("FS13", FS_PATH + "OPTIONAL MATCH (c)-[:KNOWS]->(z) SET c.p = z RETURN c.p AS v", fixture="element_writes")
case("FS14", FS_PATH + "RETURN a * 2 AS v")
case("FS15", FS_PATH + "RETURN -r AS v")
case("FS16", FS_PATH + "RETURN [1, 2, 3][a] AS v")
case("FS17", FS_PATH + "RETURN toString(a) AS v")
case("FS18", FS_PATH + "RETURN sum(a) AS v")
case("FS19", FS_PATH + "RETURN avg(r) AS v")
case("FS20", FS_PATH + "RETURN toInteger(a) AS v")
case("FS21", FS_PATH + "RETURN range(0, r) AS v")
case("FS22", FS_PATH + "RETURN nodes(p)[0] = a AS v")
case("FS23", FS_PATH + "RETURN r IN relationships(p) AS v")
case("FS24", FS_PATH + "RETURN labels(nodes(p)[1]) AS v")
case("FS25", "MATCH (x), ()-[y]->() WHERE id(x) = id(y) RETURN DISTINCT [x] = [y] AS v")
case("FS26", "MATCH (x), ()-[y]->() WHERE id(x) = id(y) RETURN DISTINCT {k: x} = {k: y} AS v")
# FS27 to FS30: a grouped aggregate of two values skips a node, as the ungrouped one does, and the
# groups of Gremlin's group() hold the vertices (0.6.4; both read the ids)
case("FS27", "MATCH (a:Person) RETURN a.w > 0 AS g, covar_samp(a, a.w) AS c, corr(a, a.w) AS r")
case("FS28", "MATCH (a:Person) RETURN covar_samp(a, a.w) AS c, corr(a, a.w) AS r")
case("FS29", "g.V().hasLabel('Person').group().by('name')", GREMLIN)
case("FS30", "g.V().hasLabel('Person').group().by(label)", GREMLIN)
# FS31 and FS32: each branch of a set operation in a CALL keeps the kind of its values (0.6.4; the
# last branch's kind read every row)
case("FS31", "CALL { MATCH (a:Person) RETURN collect(a) AS x UNION ALL MATCH (:Person)-[r:KNOWS]->() "
     "RETURN collect(r) AS x } UNWIND x AS y RETURN y.name AS name, y.since AS since")
case("FS32", "CALL { MATCH (a:Person) RETURN {k: a} AS x EXCEPT MATCH (:Person)-[r:KNOWS]->() "
     "RETURN {k: r} AS x } RETURN x.k.name AS name", GQL)
# FS33 to FS35: RETURN sorts nodes and edges by id, as WITH does (0.6.4; it sorted their records,
# the one with fewer properties first)
ordered("FS33", "MATCH (a:Person) RETURN a ORDER BY a DESC LIMIT 2")
ordered("FS34", "MATCH (a:Person {name: 'Alix'})-[r:LIVES_IN]->(c) UNWIND [r, c, a] AS x RETURN x ORDER BY x")
ordered("FS35", "MATCH (a:Person) RETURN a AS m ORDER BY id(m) DESC")
# FR: points (0.6.4; these functions were unknown). The undotted names run in both languages (FR1 to
#     FR6), Cypher's dotted ones name the same functions (FR7 and FR8), and a dotted name no function
#     has is an unknown function (FR9; it was a syntax error)
case("FR1", "UNWIND [point({longitude: 4.9041, latitude: 52.3676}), point({longitude: 1, latitude: 2, height: 3}), "
     "point({x: 1, y: 2}), point({x: 1, y: 2, z: 3})] AS p "
     "RETURN p.crs AS crs, p.srid AS srid, p.x AS x, p.y AS y, p.z AS z, p.latitude AS lat, p.height AS h")
case("FR2", "RETURN point({longitude: 4.9, latitude: 90.5}) AS p")
case("FR3", "RETURN point({longitude: 4.9, latitudes: 52.4}) AS p")
case("FR4", "MATCH (a:Person), (b:Person {name: 'Alix'}) "
     "RETURN a.name AS n, distance(point({x: a.age, y: a.w}), point({x: b.age, y: b.w})) AS d")
case("FR5", "MATCH (p:Person) RETURN p.name AS n, "
     "withinBBox(point({x: p.age, y: 0}), point({x: 28, y: 0}), point({x: 35, y: 0})) AS inside")
case("FR6", "RETURN distance(1, point({x: 1, y: 2})) AS d")
case("FR7", "MATCH (a:Person), (b:Person {name: 'Alix'}) "
     "RETURN a.name AS n, point.distance(point({x: a.age, y: a.w}), point({x: b.age, y: b.w})) AS d", CYPHER)
case("FR8", "MATCH (p:Person) RETURN p.name AS n, "
     "point.withinBBox(point({x: p.age, y: 0}), point({x: 28, y: 0}), point({x: 35, y: 0})) AS inside", CYPHER)
case("FR9", "RETURN point.length(point({x: 1, y: 2})) AS d", CYPHER)
# FR10: `x`, `y` and `z` are degrees and a height with a WGS84 number or name (0.6.4)
case("FR10", "UNWIND [point({x: 4.9041, y: 52.3676, srid: 4326}), point({x: 1, y: 2, z: 3, crs: 'wgs-84-3d'})] AS p "
     "RETURN p.longitude AS lon, p.latitude AS lat, p.height AS h, p = point({longitude: 4.9041, latitude: 52.3676}) AS same")

# FU: the sides of a pattern union are combined by name, null where a side does not bind one
#     (0.6.4; by position before, FU1 to FU3), `|` removes duplicates for each row before it
#     (FU4 to FU7), what comes before a union or a repetition runs once (FU8 to FU11), and a
#     lone node is a path of length 0 (FU12)
case("FU1", "MATCH (x:Person) | (y:City) RETURN x.name AS x, y.name AS y", GQL)
case("FU2", "MATCH (a:Person)-[:KNOWS]->(b) |+| (b:Person)-[:LIVES_IN]->(c) "
     "RETURN a.name AS a, b.name AS b, c.name AS c", GQL)
case("FU3", "MATCH (a:Person {name: 'Alix'}) MATCH (a)-[:KNOWS]->(x) | (a)-[:LIVES_IN]->(y) "
     "RETURN x.name AS x, y.name AS y", GQL)
case("FU4", "MATCH (x:Person) | (x:Person) RETURN x.name AS x", GQL)
case("FU5", "MATCH (x:Person) |+| (x:Person) RETURN x.name AS x", GQL)
case("FU6", "UNWIND [1, 1] AS i MATCH (x:City) | (x:City) RETURN i, x.name AS x", GQL)
case("FU7", "MATCH (a:Person {name: 'Alix'})-[:KNOWS]->{1,2}(b) | "
     "(a:Person {name: 'Alix'})-[:KNOWS]->{2,3}(b) RETURN count(*) AS n", GQL)
case("FU8", "UNWIND [1, 2] AS i INSERT (:FuSide {i: i})", GQL, "writes")
case("FU9", "INSERT (:FuLog) NEXT MATCH (x:FuSide) | (x:FuSide) RETURN x.i AS i", GQL, "writes")
case("FU10", "INSERT (:FuLog) NEXT MATCH ((x:FuSide)-[:K]->(m)-[:L]->(y)){1,3} RETURN count(*) AS n",
     GQL, "writes")
case("FU11", "MATCH (l:FuLog) RETURN count(l) AS n", GQL, "writes")
case("FU12", "MATCH p = ((a:City) | (a:City)<-[:LIVES_IN]-(b)) RETURN length(p) AS len", GQL)

# FV: a questioned edge (`->?`) is zero or one edge, both (ISO 22.3 GR 3 d iii): the match
#     without it binds both ends to one node and the edge to null (FV1 to FV5; 0.6.3 gave a
#     row with a null target only where no edge matched). FV6 is FV1 with `{0,1}`, the same
#     rows, and a write before the pattern runs once (FV7, FV8; twice before)
case("FV1", "MATCH (a:Person)-[:KNOWS]->?(b:Person) RETURN a.name AS a, b.name AS b", GQL)
case("FV2", "MATCH (a:Person)-[e:KNOWS]->?(b) "
     "RETURN a.name AS a, b.name AS b, e.since AS since, e IS NULL AS none", GQL)
case("FV3", "MATCH (a:Person)-[:LIVES_IN]->?(c:City) RETURN a.name AS a, c.name AS c", GQL)
case("FV4", "MATCH p = (a:Person {name: 'Alix'})-[:KNOWS]->?(b)-[:KNOWS]->?(c) "
     "RETURN length(p) AS len, b.name AS b, c.name AS c", GQL)
case("FV5", "MATCH (a:Person)-[e:KNOWS]->?(b) RETURN count(*) AS n, count(e) AS edges", GQL)
case("FV6", "MATCH (a:Person)-[:KNOWS]->{0,1}(b:Person) RETURN a.name AS a, b.name AS b", GQL)
case("FV7", "INSERT (:FvLog) NEXT MATCH (a:FvLog)-[:K]->?(b) RETURN count(*) AS n", GQL, "writes")
case("FV8", "MATCH (l:FvLog) RETURN count(l) AS n", GQL, "writes")

# FW: GQL's `<` between a node or an edge and another kind follows ORDER BY's order (0.6.4;
#     22G04 before): a node below an edge, both below every list, string and number, and only
#     a map below them. Cypher's is null, as before
case("FW1", "MATCH (a:Person {name: 'Alix'}) RETURN a < 1 AS i, a < 'x' AS s, a >= [1] AS l, "
     "a > {k: 1} AS m, a < null AS n")
case("FW2", "MATCH (a:Person {name: 'Alix'})-[e:KNOWS]->() RETURN a < e AS ae, e < 0 AS i, 'x' > e AS s")
case("FW3", "MATCH (a:Person {name: 'Alix'}), (n:Person) WHERE n.age > a RETURN n.name AS n")

# FX: a DELETE checks its nodes at the end of the clause (0.6.4): a node goes with the edges any
#     row or item of the clause deletes (FX2, refused before), and not with one it leaves (FX5)
#     or that only a second DELETE names (FX6)
for case_id, query in [
    ("FX1", "CREATE (h:FxHub {i: 1}), (h)-[:FX]->(:FxLeaf), (h)-[:FX]->(:FxLeaf)"),
    ("FX2", "MATCH (h:FxHub {i: 1})-[r:FX]->(l) DELETE h, r, l"),
    ("FX3", "MATCH (n:FxHub|FxLeaf) RETURN count(n) AS n"),
    ("FX4", "CREATE (h:FxHub {i: 2}), (h)-[:FX {k: 1}]->(:FxLeaf), (h)-[:FX {k: 2}]->(:FxLeaf)"),
    ("FX5", "MATCH (h:FxHub {i: 2})-[r:FX {k: 1}]->(l) DELETE h, r, l"),
    ("FX6", "MATCH (h:FxHub {i: 2})-[r:FX]->(l) DELETE h DELETE r"),
    ("FX7", "MATCH (n:FxHub|FxLeaf) RETURN count(n) AS n"),
]:
    case(case_id, query, CYPHER, "writes")

# FY: temporal constructors (0.6.5, #805): a map's week, ordinal and quarter fields count (FY1, the
#     year's first day before) and a value given is a base for the others (FY2, null before);
#     openCypher's texts without separators or of a week (FY3, null before) are not GQL's (FY4);
#     localdatetime keeps the local fields of an offset (FY5, the instant before), datetime does
#     not (FY6); a duration's fractions carry down (FY7, cut before); a map of two date forms is an
#     error (FY8, the year's fields before) and localtime drops an offset (FY9, kept in GQL before);
#     a cast of text that is no temporal value is an error (FY10 to FY13, null before),
#     also with text past a fraction's ninth digit (FY14, that text dropped before);
#     a fraction of many digits adds to many hours (FY15, cut before), a text is read to its end
#     (FY16, the rest dropped before) and an offset is 18 hours at most (FY17, any before);
#     a timezone moves the whole value (FY18, not before), and GQL's datetime and time
#     take a map's offset (FY19, dropped before); a temporal literal whose text gives no value is
#     an error (FY20 to FY22, a string before) and TIMESTAMP is DATETIME (FY23, an error before)
for case_id, query, languages in [
    ("FY1", "RETURN date({year: 2020, week: 53}) AS w, date({year: 2024, ordinalDay: 366}) AS o, date({year: 2024, quarter: 2, dayOfQuarter: 91}) AS q", BOTH),
    ("FY2", "RETURN date({date: date('2024-05-17'), day: 28}) AS d, toString(datetime({date: date('2024-05-17'), time: localtime('10:15')})) AS t", CYPHER),
    ("FY3", "RETURN date('2015-W30-2') AS w, date('2015202') AS o, date('201507') AS m, toString(time('2140-02')) AS t", CYPHER),
    ("FY4", "RETURN date('2015-W30-2') AS w, date('2015') AS y, time('2140') AS t, duration('P2.5W') AS d", GQL),
    ("FY5", "RETURN toString(localdatetime('2024-03-15T00:30:00+01:00')) AS a, toString(localdatetime(zoned_datetime('2024-03-15T00:30:00+01:00'))) AS b", BOTH),
    ("FY6", "RETURN datetime(zoned_datetime('2024-03-15T00:30:00+01:00')) = datetime('2024-03-14T23:30:00') AS i", GQL),
    ("FY7", "RETURN toString(duration({days: 1.5})) AS a, toString(duration({months: 0.75})) AS b, toString(duration({seconds: 2, milliseconds: -1})) AS c", BOTH),
    ("FY8", "RETURN date({year: 2024, week: 2, month: 3}) AS d", BOTH),
    ("FY9", "RETURN toString(localtime(zoned_time('12:00:00+01:00'))) AS a, toString(localtime('12:00:00+01:00')) AS b", BOTH),
    ("FY10", "RETURN CAST('Gavin' AS DATE) AS d", GQL),
    ("FY11", "RETURN CAST('2024-13-01' AS DATE) AS d", GQL),
    ("FY12", "RETURN CAST('12:34:56+02:05:59' AS TIME) AS t", GQL),
    ("FY13", "RETURN CAST('soon' AS DURATION) AS d", GQL),
    ("FY14", "RETURN CAST(CAST('12:34:56.123456789+02:05:59' AS TIME) AS STRING) AS t", GQL),
    ("FY15", "RETURN toString(duration({months: 0.3333333333333333, hours: 3000})) AS a, toString(duration({hours: 1, seconds: 0.1 + 0.2 - 0.3})) AS b", BOTH),
    ("FY16", "RETURN duration('P1D junk') AS a, duration('P1DT') AS b, duration('P+1D') AS c, date('2024-+3-+5') AS d, time('+12:05') AS e", BOTH),
    ("FY17", "RETURN toString(time('21:40+19:00')) AS a, toString(time('21:40+02:60')) AS b, toString(time('21:40+18:00')) AS c", BOTH),
    ("FY18", "RETURN toString(zoned_datetime({date: date('2024-03-15'), time: zoned_time('23:00:00+01:00'), timezone: '+05:00'})) AS a, toString(zoned_datetime({year: 2024, month: 3, day: 15, time: zoned_time('23:00:00+01:00'), timezone: '+05:00'})) AS b", BOTH),
    ("FY19", "RETURN datetime({year: 2024, month: 3, day: 15, hour: 12, timezone: '+02:00'}) = datetime('2024-03-15T10:00:00') AS i, toString(time({hour: 12, timezone: '+02:00'})) AS t", GQL),
    ("FY20", "RETURN DATE '2024-13-01' AS d", GQL),
    ("FY21", "RETURN CASE WHEN false THEN DURATION '1 day' ELSE 1 END AS d", GQL),
    ("FY22", "RETURN ZONED TIME '14:30:00' AS t", GQL),
    ("FY23", "RETURN TIMESTAMP '2024-01-15T14:30:00' = DATETIME '2024-01-15t14:30:00' AS same", GQL),
]:
    case(case_id, query, languages, "empty")

# GM: a name that UNWIND, FOR, LET or FOREACH gives again means the new value (0.6.5): writes,
#     patterns, subqueries and CALL (m) took the variable that had the name before (GM3 to GM9,
#     GM11 to GM18), and a star failed (GM10) or compared both (GM19); RETURN had the new value
#     already (GM2). A LET after a WITH runs after its WHERE and DISTINCT (GM20 to GM22), an import
#     ends when its name has a new value (GM23, GM24), and the position of a FOR takes another name
#     than its item (GM25). A path may replace a node (GM26), and an ORDER BY after the LET reads the
#     WITH's expressions (GM28) but those with a new value (GM27)
for case_id, query, languages in [
    ("GM1", "CREATE (:Gm {i: 1})-[:GM]->(:Gm {i: 2}), (:Gm {i: 3})", CYPHER),
    ("GM2", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) UNWIND [z] AS m RETURN m.i AS i", CYPHER),
    ("GM3", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) UNWIND [z] AS m SET m.unwound = true", CYPHER),
    ("GM4", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) FOREACH (m IN [z] | SET m.each = true)", CYPHER),
    ("GM5", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) UNWIND [z] AS m MATCH (a)-[:GM]->(m) RETURN a.i AS i", CYPHER),
    ("GM6", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) UNWIND [z] AS m RETURN EXISTS { MATCH (a)-[:GM]->(m) WHERE a.i = 1 } AS e", CYPHER),
    ("GM7", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) UNWIND [z] AS m CALL (m) { RETURN m.i AS j } RETURN j", CYPHER),
    ("GM8", "MATCH (n:Gm) RETURN n.i AS i, n.unwound AS u, n.each AS e", CYPHER),
    ("GM9", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) FOREACH (m IN [z] | DETACH DELETE m)", CYPHER),
    ("GM10", "MATCH (m:Gm {i: 3}) UNWIND [7] AS m RETURN *", CYPHER),
    ("GM11", "MATCH (n:Gm) RETURN n.i AS i", CYPHER),
    ("GM12", "INSERT (:Gm {i: 1})-[:GM]->(:Gm {i: 2}), (:Gm {i: 3})", GQL),
    ("GM13", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) LET m = z SET m.given = true", GQL),
    ("GM14", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) FOR m IN [z] SET m.unwound = true", GQL),
    ("GM15", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) LET m = z MATCH (a)-[:GM]->(m) RETURN a.i AS i", GQL),
    ("GM16", "MATCH (n:Gm) RETURN n.i AS i, n.given AS g, n.unwound AS u", GQL),
    ("GM17", "MATCH (z:Gm {i: 2}), (m:Gm {i: 3}) LET m = z DETACH DELETE m", GQL),
    ("GM18", "MATCH (n:Gm) RETURN n.i AS i", GQL),
]:
    case(case_id, query, languages, "writes")
case("GM19", "MATCH (m:Person) UNWIND [7] AS m WITH DISTINCT * RETURN m")
case("GM20", "MATCH (m:Person) WITH m WHERE m.age = 30 LET m = 5 RETURN m", GQL)
case("GM21", "MATCH (n:Person {name: 'Gus'}) WITH n LET a = 1, b = a RETURN b", GQL)
case("GM22", "MATCH (n:Person) WITH DISTINCT n.age AS x LET x = 1 RETURN x", GQL)
case("GM23", "MATCH (m:Person) CALL (m) { UNWIND [7] AS m WITH 1 AS x RETURN m AS j } RETURN j")
case("GM24", "MATCH (m:Person) CALL (m) { UNWIND [7] AS m WITH count(*) AS x RETURN m AS j } RETURN j.age AS a")
case("GM25", "FOR x IN [5, 6] WITH ORDINALITY x RETURN x", GQL)
case(
    "GM26",
    "MATCH (m:Person {name: 'Gus'}) MATCH p = (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'}) LET m = p RETURN path_length(m) AS l",
    GQL,
)
case("GM27", "MATCH (n:Person)-[:KNOWS]-() WITH n.name AS x, count(*) AS c LET c = 0 - c ORDER BY count(*) DESC, x RETURN x", GQL)
case("GM28", "MATCH (n:Person)-[:KNOWS]-() WITH n.name AS x, count(*) AS c LET y = 1 ORDER BY count(*) DESC, x RETURN x", GQL)
# GA: the items of one SET apply in the order written (0.6.5): in GQL a property item after a map
#     item on the same variable was lost (GA2, GA4, GA6), and a value read what the map item before
#     it replaced (GA8) or a later item set (GA10). A value on another variable is still GQL's own,
#     read before the map item (GA12: 1, where Cypher gives 7). A duplicate is found in that order
#     too: GA16 ran before, GA18 was refused
for case_id, query in [
    ("GA1", "INSERT (:GaP {k: 1, n: 1})-[:GA {k: 1}]->(:GaQ {k: 2, n: 2})"),
    ("GA2", "MATCH (p:GaP) SET p = {k: 1, n: 1}, p.name = 'x'"),
    ("GA3", "MATCH (p:GaP) RETURN p.k AS k, p.n AS n, p.name AS name"),
    ("GA4", "MATCH (p:GaP) SET p += {name: 'y'}, p.name = 'z'"),
    ("GA5", "MATCH (p:GaP) RETURN p.k AS k, p.n AS n, p.name AS name"),
    ("GA6", "MATCH (:GaP)-[r:GA]->() SET r = {k: 9}, r.w = 5"),
    ("GA7", "MATCH (:GaP)-[r:GA]->() RETURN r.k AS k, r.w AS w"),
    ("GA8", "MATCH (p:GaP) SET p += {n: 7}, p.y = p.n"),
    ("GA9", "MATCH (p:GaP) RETURN p.n AS n, p.y AS y"),
    ("GA10", "MATCH (p:GaP), (q:GaQ) SET p = properties(q), q.x = 5"),
    ("GA11", "MATCH (p:GaP), (q:GaQ) RETURN p.n AS n, p.x AS x, q.x AS other"),
    ("GA12", "MATCH (p:GaP), (q:GaQ) SET p = {n: 1} SET p = {n: 7}, q.prev = p.n"),
    ("GA13", "MATCH (p:GaP), (q:GaQ) RETURN p.n AS n, q.prev AS prev"),
    ("GA14", "CREATE CONSTRAINT ga_key FOR (n:GaU) ON (n.key) UNIQUE"),
    ("GA15", "INSERT (:GaU {i: 1, key: 0}), (:GaU {i: 2, key: 1}), (:GaU {i: 3, key: 10}), "
     "(:GaU {i: 4, key: 11})"),
    ("GA16", "MATCH (a:GaU {i: 1}), (b:GaU {i: 2}) SET a = {i: 1, key: 1}, b.key = 2"),
    ("GA17", "MATCH (n:GaU) RETURN n.i AS i, n.key AS key ORDER BY i"),
    ("GA18", "MATCH (a:GaU {i: 3}), (b:GaU {i: 4}) SET a = {i: 3, key: 13}, b.key = 10"),
    ("GA19", "MATCH (n:GaU) RETURN n.i AS i, n.key AS key ORDER BY i"),
]:
    case(case_id, query, GQL, "writes")

# GD: a clause before a write reads the graph as it was before the write, for every row (0.6.5;
#     from row 2,049 on, and from row 2 with MERGE, FOREACH and CALL, it read the new values).
#     Each language has its own node
for case_id, language, query in [
    ("GD1", GQL, "INSERT (:GdOne {age: 7})"),
    ("GD2", GQL, "MATCH (n:GdOne) UNWIND range(1, 5000) AS i WITH n, i, n.age AS p "
                 "SET n.age = 100 WITH p, count(*) AS c RETURN p, c"),
    ("GD3", GQL, "MATCH (n:GdOne) UNWIND range(1, 3) AS i WITH n, i, n.age AS p "
                 "CALL (n) { SET n.age = 7 RETURN 1 AS one } WITH p, count(*) AS c RETURN p, c"),
    ("GD4", GQL, "MATCH (n:GdOne) RETURN n.age AS age"),
    ("GD5", CYPHER, "CREATE (:GdTwo {age: 7})"),
    ("GD6", CYPHER, "MATCH (n:GdTwo) UNWIND range(1, 5000) AS i WITH n, i WHERE n.age = 7 "
                    "SET n.age = 100 RETURN count(*) AS c"),
    ("GD7", CYPHER, "MATCH (n:GdTwo) UNWIND range(1, 3) AS i WITH n, i, n.age AS p "
                    "MERGE (m:GdTwo) ON MATCH SET m.age = 7 RETURN p, count(*) AS c"),
    ("GD8", CYPHER, "MATCH (n:GdTwo) UNWIND range(1, 3) AS i WITH n, i, n.age AS p "
                    "FOREACH (x IN [1] | SET n.age = 100) RETURN p, count(*) AS c"),
    ("GD9", CYPHER, "MATCH (n:GdTwo) RETURN n.age AS age"),
]:
    case(case_id, query, language, "writes")
# GD10 to GD25: writes right above each other: each row goes through all of them before the next
#     one, also where a node has two names (GQL is GD10 to GD17, Cypher the same from GD18)
for language, label, create, first in [(GQL, "GdThree", "INSERT", 10), (CYPHER, "GdFour", "CREATE", 18)]:
    for number, query in enumerate(
        [
            f"{create} (:{label} {{n: 100, b: 0}})",
            f"MATCH (n:{label}) UNWIND [10, 20, 30] AS x WITH n, x, n.n AS p {create} (:GdLog {{v: p}}) "
            "SET n.n = n.n + x WITH p, count(*) AS c RETURN p, c",
            f"MATCH (n:{label}) RETURN n.n AS n",
            f"MATCH (n:{label}) UNWIND [1, 2, 3] AS x UNWIND [n] AS m SET n.n = n.n + x, m.b = m.b + n.n",
            f"MATCH (n:{label}) RETURN n.n AS n, n.b AS b",
            f"MATCH (n:{label}) UNWIND [1, 2, 3] AS x UNWIND [n] AS m SET n.n = n.n + x SET m.b = m.b + n.n",
            f"MATCH (n:{label}) UNWIND range(1, 5000) AS x WITH n, x WHERE n.n > 0 {create} (:GdLog {{v: x}}) "
            "SET n.n = n.n + 1",
            f"MATCH (n:{label}) RETURN n.n AS n, n.b AS b",
        ],
        start=first,
    ):
        case(f"GD{number}", query, language, "writes")

# GN: a file loaded after another clause (0.6.5): Cypher's LOAD CSV keeps the clauses before it, as
#     GQL's LOAD DATA does (GQL is GN1 to GN8, Cypher the same from GN9). Each write case is
#     followed by what it left.
GN_FILE = os.path.join(SCRATCH.name, "gn.csv").replace("\\", "/")
with open(GN_FILE, "w", encoding="utf-8") as file:
    file.write("i\n1\n2\n")
GN_LOAD = [
    (GQL, "g", 1, f"LOAD DATA FROM '{GN_FILE}' FORMAT CSV WITH HEADERS AS row", "INSERT"),
    (CYPHER, "c", 9, f"LOAD CSV WITH HEADERS FROM '{GN_FILE}' AS row", "CREATE"),
]
for language, letter, first, load, create in GN_LOAD:
    for number, query in enumerate(
        [
            f"{load} RETURN toInteger(row.i) AS k",
            f"UNWIND [1, 2, 3] AS x {load} RETURN toInteger(row.i) AS k",
            f"UNWIND [1, 2, 3] AS x {load} RETURN x * 10 + toInteger(row.i) AS k",
            f"{create} (:GnMade{letter}) WITH 1 AS one {load} RETURN toInteger(row.i) AS k",
            f"MATCH (a:GnMade{letter}) RETURN count(a) AS c",
            f"{create} (:GnGone{letter} {{i: 1}}), (:GnGone{letter} {{i: 2}})",
            f"MATCH (n:GnGone{letter}) DETACH DELETE n {load} RETURN toInteger(row.i) AS k",
            f"MATCH (n:GnGone{letter}) RETURN count(n) AS c",
        ],
        start=first,
    ):
        case(f"GN{number}", query, language, "writes")
# GE: a stored procedure that writes runs for every row (0.6.5; a LIMIT stopped it after the
#     first 1,024). Each language has its own counter
for case_id, language, query in [
    ("GE1", GQL, "INSERT (:GeOne {v: 0}), (:GeTwo {v: 0})"),
    ("GE2", GQL, "CREATE PROCEDURE ge_one() RETURNS (done INTEGER) AS "
                 "{ MATCH (h:GeOne) SET h.v = h.v + 1 RETURN 1 AS done }"),
    ("GE3", GQL, "CREATE PROCEDURE ge_two() RETURNS (done INTEGER) AS "
                 "{ MATCH (h:GeTwo) SET h.v = h.v + 1 RETURN 1 AS done }"),
    ("GE4", GQL, "UNWIND range(1, 2100) AS i CALL ge_one() YIELD done RETURN done LIMIT 1"),
    ("GE5", GQL, "MATCH (h:GeOne) RETURN h.v AS v"),
    ("GE6", CYPHER, "UNWIND range(1, 2100) AS i CALL ge_two() YIELD done RETURN done LIMIT 1"),
    ("GE7", CYPHER, "MATCH (h:GeTwo) RETURN h.v AS v"),
]:
    case(case_id, query, language, "writes")

# GW: a subquery whose pattern ends at a node of the row (0.6.5; it matched any node there): an
#     EXISTS that reads another name of the row in its WHERE (GW1 to GW3, wrong in GQL; GW4 was
#     right), and one whose second pattern reaches the node (GW5 wrong in GQL, GW6 and GW7 in
#     both). Writes and what they left are GW11 to GW27. From the node on (GW10) it was right already
GW_ROWS = "RETURN n.name AS a, m.name AS b"
for case_id, test in [
    ("GW1", "EXISTS { MATCH (x)-[:KNOWS]->(m) WHERE x.age < n.age }"),
    ("GW2", "NOT EXISTS { MATCH (x)-[:KNOWS]->(m) WHERE x.age < n.age }"),
    ("GW3", "n.age > 100 OR EXISTS { MATCH (x)-[:KNOWS]->(m) WHERE x.age < n.age }"),
    ("GW4", "EXISTS { MATCH (x:Person), (m:Person) WHERE x.age < n.age }"),
    ("GW5", "EXISTS { MATCH (n)-[:LIVES_IN]->(c), (x)-[:KNOWS]->(m)-[:LIVES_IN]->(c) }"),
    ("GW6", "COUNT { MATCH (x)-[:LIVES_IN]->(c), (x)-[:KNOWS]->(m) WHERE x.age < n.age } > 0"),
    ("GW10", "EXISTS { MATCH (m)<-[:KNOWS]-(x) WHERE x.age < n.age }"),
]:
    case(case_id, f"MATCH (n:Person), (m:Person) WHERE {test} {GW_ROWS}")
case("GW7", "MATCH (m:Person) RETURN m.name AS a, COUNT { MATCH (x)-[:LIVES_IN]->(c), (x)-[:KNOWS]->(m) } AS b")
for language, letter, first, create in [(GQL, "g", 11, "INSERT"), (CYPHER, "c", 21, "CREATE")]:
    for number, query in enumerate(
        [
            f"{create} (:GwUser{letter} {{k: 1}})-[:HAS]->(:GwTag{letter} {{k: 1}})-[:ON]->(:GwItem{letter} {{i: 1}})",
            f"{create} (:GwTag{letter} {{k: 5}})-[:ON]->(:GwItem{letter} {{i: 2}}), (:GwItem{letter} {{i: 3}})",
            f"MATCH (p:GwUser{letter}), (i:GwItem{letter}) WHERE EXISTS {{ MATCH (t)-[:ON]->(i) WHERE t.k = p.k }} SET i.a = 1",
            f"MATCH (i:GwItem{letter}) WHERE COUNT {{ MATCH (u)-[:HAS]->(t), (t)-[:ON]->(i) }} = 0 SET i.b = 1",
            f"MATCH (i:GwItem{letter}) RETURN i.i AS i, i.a AS a, i.b AS b",
            f"MATCH (i:GwItem{letter}) WHERE COUNT {{ MATCH (u)-[:HAS]->(t), (t)-[:ON]->(i) }} > 0 DETACH DELETE i",
            f"MATCH (i:GwItem{letter}) RETURN i.i AS i",
        ],
        start=first,
    ):
        case(f"GW{number}", query, language, "writes")
# GZ: a path name is given once (0.6.5): two paths of one MATCH (GZ1), and in Cypher a path after a
#     bound variable (GZ2 to GZ5), are errors; a later GQL MATCH joins on the path. A subquery (GZ6)
#     and a clause after a WITH without the name (GZ7) have their own path. The MATCH clauses of a
#     VALUE body share their variables (GZ8)
GZ_FIRST = "MATCH p = (a:Person)-[:KNOWS]->(b)"
GZ_AGAIN = "p = (c:Person {name: 'Alix'})-[:KNOWS]->(d)"
GZ_END = "RETURN a.name AS a, b.name AS b, c.name AS c, d.name AS d ORDER BY a, b, c, d"
case("GZ1", f"{GZ_FIRST}, {GZ_AGAIN} {GZ_END}")
case("GZ2", f"{GZ_FIRST} MATCH {GZ_AGAIN} {GZ_END}")
case("GZ3", f"{GZ_FIRST} WITH p, a, b MATCH {GZ_AGAIN} {GZ_END}")
case("GZ4", f"{GZ_FIRST} OPTIONAL MATCH {GZ_AGAIN} {GZ_END}")
case("GZ5", "MATCH (n:Person) WITH n, n.age AS m MATCH m = (n)-[:KNOWS]->(z) RETURN z.name AS z ORDER BY z")
case("GZ6", f"{GZ_FIRST} WHERE EXISTS {{ MATCH p = (b)-[:KNOWS]->() }} RETURN a.name AS a ORDER BY a")
case("GZ7", f"{GZ_FIRST} WITH a, b MATCH {GZ_AGAIN} {GZ_END}")
case("GZ8", "RETURN VALUE { MATCH (a:Person {name: 'Gus'}) MATCH (a)-[:KNOWS]-(b) RETURN max(b.name) AS n } AS n", GQL)
# GZ9 to GZ11: the path of a body with two edges is its own too; it asked for the path of the row
case("GZ9", f"{GZ_FIRST} WHERE EXISTS {{ MATCH p = (b)-[:KNOWS]-()-[:KNOWS]-() }} RETURN a.name AS a ORDER BY a")
case("GZ10", f"{GZ_FIRST} WHERE EXISTS {{ MATCH p = (b)-[:KNOWS]-()-[:KNOWS]-() WHERE length(p) = 2 }} RETURN a.name AS a ORDER BY a")
case("GZ11", f"{GZ_FIRST} CALL {{ MATCH p = ((c)-[:KNOWS]-(m)-[:KNOWS]-(d)){{1}} RETURN max(length(p)) AS n }} RETURN a.name AS a, n ORDER BY a, n", GQL)

# GI: ORDER BY of an alias that a variable another item reads has too (0.6.5; after DISTINCT or
#     an aggregate it sorted by the other item)
for number, query in enumerate(
    [
        "UNWIND [2, 1, 3] AS m RETURN DISTINCT -m AS m, m AS o ORDER BY m LIMIT 1",
        "UNWIND [2, 1, 3] AS m RETURN m AS o, -m AS m, count(*) AS c ORDER BY m LIMIT 1",
        "UNWIND [2, 1, 3] AS m WITH DISTINCT -m AS m, m AS o ORDER BY m + 0 LIMIT 1 RETURN m, o",
        "UNWIND [2, 1, 3] AS m WITH -m AS m, m AS o, count(*) AS c ORDER BY m LIMIT 1 RETURN m, o",
        "UNWIND [2, 1, 3] AS m RETURN -m AS m, m AS o ORDER BY m LIMIT 1",
    ],
    start=1,
):
    for language, first in [(GQL, 0), (CYPHER, 5)]:
        ordered(f"GI{number + first}", query, language)

# GF: clauses after a CALL ... YIELD in the middle of a statement (0.6.5; the yielded name was
#     free for them, so a pattern or a new node replaced its value)
for number, query in enumerate(
    [
        "MATCH (a:GfNode)-[:GF]->(b) RETURN m, b.i AS i",
        "MATCH (a)-[:GF]->(m) RETURN m",
        "MATCH (a)-[:GF*1..2]->(b) RETURN m, b.i AS i",
        "OPTIONAL MATCH (a)-[:GF]->(b {i: m}) RETURN m, b.i AS i",
        "MATCH (a)-[:GF]->(b) WHERE b.i = m RETURN m, b.i AS i",
        "MATCH (a)-[:GF]->(b), (c:GfNode {i: m}) RETURN b.i AS b, c.i AS c",
        "MATCH (a)-[:GF]->(b) WITH m, count(b) AS c RETURN m, c",
        "RETURN m, COUNT { MATCH (a)-[:GF]->(b) WHERE b.i = m } AS c",
        "CREATE (m:GfMade) RETURN 1 AS one",
        "MERGE (m:GfMade) RETURN 1 AS one",
    ],
    start=1,
):
    if number == 1:
        case("GF0", "INSERT (:GfNode {i: 1})-[:GF]->(:GfNode {i: 2})-[:GF]->(:GfNode {i: 3})", GQL, "writes")
        case("GF00", "CREATE PROCEDURE gf_two() RETURNS (m INTEGER) AS "
                     "{ UNWIND [2, 3] AS m RETURN m }", GQL, "writes")
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        case(f"GF{number + first}", f"MATCH (a:GfNode) CALL gf_two() YIELD m {query}", language, "writes")
for case_id, query in [
    ("GF11", "MATCH (a:GfNode) CALL gf_two() YIELD m WITH *, count(*) AS c RETURN m, c"),
    ("GF12", "MATCH (a:GfNode) WITH a.i AS i CALL gf_two() YIELD m RETURN *, count(*) AS c"),
]:
    case(case_id, query, CYPHER, "writes")
for number, test in enumerate(["EXISTS", "NOT EXISTS"], start=13):
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        case(f"GF{number + first}",
             "MATCH (a:GfNode) CALL gf_two() YIELD m MATCH (a)-[:GF]->(b) "
             f"WHERE {test} {{ MATCH (b)<-[:GF]-(c) WHERE m = 2 }} RETURN count(*) AS c", language, "writes")
for case_id, query in [
    ("GF15", "MATCH (a:GfNode) CALL gf_two() YIELD m RETURN m % 2 AS m, count(*) AS c GROUP BY m"),
    ("GF16", "MATCH (a:GfNode) RETURN a.i % 2 AS a, count(*) AS c GROUP BY a"),
    ("GF17", "MATCH (a:GfNode {i: 1}), (b:GfNode {i: 3}) MERGE (a)-[:GF]->(b:GfNode) RETURN b.i AS i"),
]:
    case(case_id, query, GQL, "writes")

# GP: a condition on the outer node inside a NOT EXISTS stays there (0.6.5): it was also applied to an
#     OPTIONAL MATCH after the filter, whose values came back null (GP1, GP2). Alone in the filter's
#     EXISTS (GP3) or with a condition on both nodes (GP4) it was right already
for case_id, test in [
    ("GP1", "NOT EXISTS { MATCH (n)-[:KNOWS]->(m) WHERE n.age = 30 }"),
    ("GP2", "NOT EXISTS { MATCH (n)-[:KNOWS]->(m)-[:KNOWS]->(o) WHERE n.age = 30 }"),
    ("GP3", "EXISTS { MATCH (n)-[:KNOWS]->(m) WHERE n.age = 30 }"),
    ("GP4", "NOT EXISTS { MATCH (n)-[:KNOWS]->(m) WHERE m.age > n.age }"),
]:
    case(case_id, f"MATCH (n:Person) WHERE {test} OPTIONAL MATCH (n)-[:KNOWS]->(k) RETURN n.name AS a, k.name AS b")

# GX: what a subquery, a list pattern and an OPTIONAL MATCH read of their row (0.6.5): a filter
#     before an OPTIONAL MATCH (GX1 to GX3), a list pattern (GX4, GX5), a cycle in an EXISTS (GX6,
#     GX7) and after another OPTIONAL MATCH (GX8, GX9), a null or an offset as the value an EXISTS
#     reads (GX10 to GX13), a null node (GX14 to GX17). Writes and what they left are GX21 to GX34
GX_NULL = "MATCH (n:Person) OPTIONAL MATCH (n)-[:LIVES_IN]->(b:Nowhere)"
GX_TIMES = "UNWIND [time('12:00:00+02:00'), time('10:00:00Z')] AS x WITH x"
for case_id, query in [
    ("GX1", "MATCH (n:Person) WHERE NOT EXISTS { MATCH (n)-[:KNOWS]->(m) WHERE n.age = 999 } OPTIONAL MATCH (n)-[:KNOWS]->(f) RETURN n.name AS a, f.name AS b"),
    ("GX2", "MATCH (n:Person)-[:KNOWS]->(m) WHERE n.age > 0 AND NOT EXISTS { MATCH (m)-[:KNOWS]->() } OPTIONAL MATCH (n)-[:KNOWS]->(f) RETURN n.name AS a, m.name AS b, f.name AS c"),
    ("GX3", "MATCH (n:Person)-[:KNOWS]->(m) WHERE n.age > 0 AND EXISTS { MATCH (m)-[:KNOWS]->() } OPTIONAL MATCH (n)-[:KNOWS]->(f) RETURN n.name AS a, m.name AS b, f.name AS c"),
    ("GX6", "MATCH (n:Person) WHERE EXISTS { MATCH (x)<-[:LIVES_IN]-()-[:KNOWS]->(x) } RETURN n.name AS a"),
    ("GX7", "MATCH (n:Person) WHERE NOT EXISTS { MATCH (x)<-[:LIVES_IN]-()-[:KNOWS]->(x) } RETURN n.name AS a"),
    ("GX8", "MATCH (c:City), (n:Person) OPTIONAL MATCH (n)-[:LIVES_IN]->(c) OPTIONAL MATCH (n)-[:KNOWS]->(m)-[:KNOWS]->(n) RETURN c.name AS a, n.name AS b, m.name AS c"),
    ("GX9", "MATCH (c:City), (n:Person) OPTIONAL MATCH (n)-[:KNOWS]->(m)-[:KNOWS]->(n) OPTIONAL MATCH (n)-[:LIVES_IN]->(c)<-[:LIVES_IN]-(o) RETURN c.name AS a, n.name AS b, m.name AS c, o.name AS d"),
    ("GX10", "UNWIND [1, null] AS x WITH x WHERE EXISTS { MATCH (:Person) WHERE x IS NULL } RETURN x"),
    ("GX11", "UNWIND [1, null] AS x WITH x WHERE NOT EXISTS { MATCH (:Person) WHERE x IS NULL } RETURN x"),
    ("GX12", f"{GX_TIMES} WHERE EXISTS {{ MATCH (:Person) WHERE x.hour = 12 }} RETURN toString(x) AS x"),
    ("GX13", f"{GX_TIMES} WHERE NOT EXISTS {{ MATCH (:Person) WHERE x.hour = 12 }} RETURN toString(x) AS x"),
    ("GX14", f"{GX_NULL} MATCH (b) RETURN n.name AS a"),
    ("GX15", f"{GX_NULL} OPTIONAL MATCH (b) RETURN n.name AS a"),
    ("GX16", f"{GX_NULL} WITH n, b WHERE NOT EXISTS {{ MATCH (b) }} RETURN n.name AS a"),
    ("GX17", f"{GX_NULL} RETURN n.name AS a, COUNT {{ MATCH (b) }} AS b"),
]:
    case(case_id, query)
case("GX4", "MATCH (n:Person)-[:KNOWS]->(m) RETURN n.name AS a, m.name AS b, size([(m)<-[:KNOWS]-(x) WHERE (n)-[:LIVES_IN]->(:City {name: 'Amsterdam'}) | x.name]) AS c", CYPHER)
case("GX5", "MATCH (n:Person)-[:KNOWS]->(m) RETURN n.name AS a, m.name AS b, size([(m)<-[:KNOWS]-(x) WHERE EXISTS { MATCH (y:Person) WHERE y.age > n.age } | x.name]) AS c", CYPHER)
for language, letter, first, create, different in [(GQL, "g", 21, "INSERT", "DIFFERENT EDGES "), (CYPHER, "c", 31, "CREATE", "")]:
    for number, query in enumerate(
        [
            f"{create} (a:GxOne{letter} {{i: 1}})-[:GX{letter}]->(:GxOne{letter} {{i: 2}}), (a)-[:GX{letter}]->(:GxOne{letter} {{i: 3}})",
            f"MATCH (a:GxOne{letter} {{i: 1}}) WHERE NOT EXISTS {{ MATCH (a)-[:GX{letter}]->(b) WHERE a.i = 9 }} OPTIONAL MATCH (a)-[:GX{letter}]->(f) SET f.a = 1",
            f"MATCH (a:GxOne{letter}) WHERE EXISTS {{ MATCH {different}(n)<-[:GX{letter}]-()-[:GX{letter}]->(n) }} OR EXISTS {{ MATCH (:GxOne{letter}) WHERE a.none IS NULL AND a.i = 2 }} DETACH DELETE a",
            f"MATCH (a:GxOne{letter}) RETURN a.i AS i, a.a AS a",
        ],
        start=first,
    ):
        case(f"GX{number}", query, language, "writes")

# GT: tests of an element that an expression gives, or of an edge or a null, under NOT (0.6.5): the
#     label test was null and dropped every row, and property_exists of a null was false.
case("GT1", "MATCH (a)-[e]->(b) WHERE NOT e:KNOWS RETURN a.name AS a, b.name AS b")
case("GT2", "MATCH (p) WHERE NOT EXISTS { MATCH (p)-[e]->() WHERE startNode(e):Person } RETURN p.name AS a")
case("GT3", "MATCH (a:Person) OPTIONAL MATCH (a)-[:KNOWS]->(b) WITH a, b WHERE NOT property_exists(b, 'w') RETURN a.name AS a, b.name AS b", CYPHER)
case("GT4", "MATCH (a:Person) OPTIONAL MATCH (a)-[:KNOWS]->(b) FILTER NOT property_exists(b, 'w') RETURN a.name AS a, b.name AS b", GQL)
# GG: a subquery after a union of path patterns whose first side does not bind the name it reads
#     (0.6.5; it read the next side's nodes as numbers). GG3 and GG4 have the sides swapped
GG_KNOWS, GG_LIVES = "(n:Person)-[:KNOWS]->(m)", "(n:Person)-[:LIVES_IN]->(c)"
for case_id, sides, test in [
    ("GG1", f"{GG_KNOWS} |+| {GG_LIVES}", "EXISTS { MATCH (c:City) }"),
    ("GG2", f"{GG_KNOWS} | {GG_LIVES}", "NOT EXISTS { MATCH (c)<-[:LIVES_IN]-(n) }"),
    ("GG3", f"{GG_LIVES} |+| {GG_KNOWS}", "EXISTS { MATCH (c:City) }"),
    ("GG4", f"{GG_LIVES} | {GG_KNOWS}", "NOT EXISTS { MATCH (c)<-[:LIVES_IN]-(n) }"),
]:
    case(case_id, f"MATCH {sides} WHERE {test} RETURN n.name AS a, m.name AS b, c.name AS c", GQL)

# GY: a condition in the pattern of a subquery that reads the row (0.6.5; it read null): beside a
#     WHERE that reads it too (GY1 to GY5, wrong in GQL) and in a second pattern (GY6 to GY9, wrong
#     in both). GY10 was right already. Writes and what they left are GY11 to GY26.
#     Outside a subquery, in a pattern that comes to the row's node after the condition: GY27 to GY32
#     (wrong in both but GY28), and the writes GY35 to GY46. GY33 and GY34, right already, hold a name that a
#     subquery binds apart from the same name in a later MATCH.
GY_NAMED = "MATCH (q:Person {name: n.name}) WHERE q.age > n.age - 1"
GY_SECOND = "MATCH (q)-[:KNOWS]->(r), (r)-[:KNOWS]->(s {name: n.name})"
for case_id, test in [
    ("GY1", f"EXISTS {{ {GY_NAMED} }}"),
    ("GY2", f"NOT EXISTS {{ {GY_NAMED} }}"),
    ("GY3", f"n.age > 100 OR EXISTS {{ {GY_NAMED} }}"),
    ("GY4", "EXISTS { MATCH (q:Person)-[:KNOWS]->(r {age: n.age}) WHERE q.age > n.age }"),
    ("GY5", "EXISTS { MATCH (q:Person)-[:KNOWS]->(r) MATCH (r {name: n.name}) WHERE q.age > n.age }"),
    ("GY6", f"EXISTS {{ {GY_SECOND} }}"),
    ("GY7", f"COUNT {{ {GY_SECOND} }} = 0"),
    ("GY8", "EXISTS { MATCH (q {age: n.age}), (n)-[:KNOWS]->(r) }"),
    ("GY10", "EXISTS { MATCH (q:Person)-[:KNOWS]->(r {age: n.age}) }"),
]:
    case(case_id, f"MATCH (n:Person) WHERE {test} RETURN n.name AS a")
case("GY9", f"MATCH (n:Person) RETURN n.name AS a, COUNT {{ {GY_SECOND} }} AS b")
for language, letter, first, create in [(GQL, "g", 11, "INSERT"), (CYPHER, "c", 19, "CREATE")]:
    named = f"MATCH (q:Gy{letter} {{k: n.k}}) WHERE q.v > n.v"
    second = "MATCH (q)-[:GY]->(r), (r)-[:GY]->(s {v: n.v})"
    for number, query in enumerate(
        [
            f"{create} (:Gy{letter} {{k: 1, v: 1}})-[:GY]->(:Gy{letter} {{k: 1, v: 2}})-[:GY]->(:Gy{letter} {{k: 2, v: 3}})",
            f"MATCH (n:Gy{letter}) WHERE EXISTS {{ {named} }} SET n.a = 1",
            f"MATCH (n:Gy{letter}) WHERE COUNT {{ {second} }} > 0 SET n.b = 1",
            f"MATCH (n:Gy{letter}) RETURN n.v AS v, n.a AS a, n.b AS b",
            f"MATCH (n:Gy{letter}) WHERE NOT EXISTS {{ {second} }} SET n.c = 1",
            f"MATCH (n:Gy{letter}) RETURN n.v AS v, n.c AS c",
            f"MATCH (n:Gy{letter}) WHERE NOT EXISTS {{ {named} }} DETACH DELETE n",
            f"MATCH (n:Gy{letter}) RETURN n.v AS v",
        ],
        start=first,
    ):
        case(f"GY{number}", query, language, "writes")
for case_id, query in [
    ("GY27", "MATCH (n:Person) OPTIONAL MATCH (q {city: n.city})-[:KNOWS]->(n) RETURN n.name AS a, q.name AS b"),
    ("GY28", "MATCH (n:Person) OPTIONAL MATCH (n)<-[:KNOWS]-(q {city: n.city}) RETURN n.name AS a, q.name AS b"),
    ("GY29", "MATCH (n:Person) OPTIONAL MATCH (q {city: n.city})-[:KNOWS*1..2]->(n) RETURN n.name AS a, q.name AS b"),
    ("GY30", "MATCH (n:Person) MATCH (q), (q)-[:KNOWS]->(r {city: n.city})<-[:KNOWS]-(n) RETURN n.name AS a, q.name AS b"),
    ("GY31", "MATCH (n:Person) RETURN n.name AS a, COUNT { MATCH (q {city: n.city})-[:KNOWS]->(n) } AS b"),
    ("GY32", "MATCH (n:Person) WHERE EXISTS { MATCH (q {city: n.city})-[:KNOWS]->(n) } RETURN n.name AS a"),
    ("GY33", "MATCH (n:Person) WHERE EXISTS { MATCH (n)-[:KNOWS]->(q {city: n.city}) } MATCH (n)-[:KNOWS]->(q) RETURN n.name AS a, q.name AS b"),
    ("GY34", "MATCH (n:Person) WHERE COUNT { MATCH (q:Person) } = 0 MATCH (q:Person) RETURN n.name AS a, q.name AS b"),
]:
    case(case_id, query)
for language, letter, first, create in [(GQL, "h", 35, "INSERT"), (CYPHER, "d", 41, "CREATE")]:
    found = f"MATCH (n:Gy{letter}) OPTIONAL MATCH (q {{k: n.k}})-[:GY]->(n)"
    for number, query in enumerate(
        [
            f"{create} (:Gy{letter} {{k: 1, v: 1}})-[:GY]->(:Gy{letter} {{k: 1, v: 2}})-[:GY]->(:Gy{letter} {{k: 2, v: 3}})",
            f"{found} RETURN n.v AS v, q.v AS q",
            f"{found} SET n.a = q.v",
            f"MATCH (n:Gy{letter}) RETURN n.v AS v, n.a AS a",
            f"{found} WITH n, count(q) AS c WHERE c = 0 DETACH DELETE n",
            f"MATCH (n:Gy{letter}) RETURN n.v AS v",
        ],
        start=first,
    ):
        case(f"GY{number}", query, language, "writes")
#     A subquery in a pattern that names an element the same MATCH binds later: GY47 to GY56; DIFFERENT EDGES over a repeated pattern: GY57;
#     what the nodes of a repeated pattern ask, for each step: GY58 to GY63
#     (wrong but the creates: the subquery had an element of its own).
for language, letter, first, create in [(GQL, "e", 47, "INSERT"), (CYPHER, "l", 51, "CREATE")]:
    found = f"MATCH (q:Gy{letter} {{k: COUNT {{ MATCH (n)-[:GY]->() }}}})<-[:GY]-(n:Gy{letter})"
    for number, query in enumerate(
        [
            f"{create} (:Gy{letter} {{k: 1, v: 1}})-[:GY]->(:Gy{letter} {{k: 1, v: 2}})-[:GY]->(:Gy{letter} {{k: 7, v: 3}})",
            f"{found} RETURN n.v AS v, q.v AS q",
            f"{found} DETACH DELETE q",
            f"MATCH (n:Gy{letter}) RETURN n.v AS v",
        ],
        start=first,
    ):
        case(f"GY{number}", query, language, "writes")
for case_id, query in [
    ("GY55", "MATCH (q:Person WHERE EXISTS { MATCH (n {name: 'Alix'}) })<-[:KNOWS]-(n) RETURN n.name AS a, q.name AS b"),
    ("GY56", "MATCH (q:Person WHERE NOT EXISTS { MATCH (n {name: 'Alix'}) }), (n)-[:KNOWS]->(q) RETURN n.name AS a, q.name AS b"),
    ("GY57", "MATCH DIFFERENT EDGES ((a)-[e:KNOWS]->(b)-[f:KNOWS]->(c)){1,2} RETURN count(*) AS n"),
    ("GY58", "MATCH (s)((a)-[e]->(b:City)){1,2}(t) RETURN s.name AS a, t.name AS b"),
    ("GY59", "MATCH (s)((a)-[e:KNOWS]->(b {w: 101})){1,2}(t) RETURN s.name AS a, t.name AS b"),
    ("GY60", "MATCH (s)((a)-[e:KNOWS]->(b WHERE b.w > 101)){1,2}(t) RETURN s.name AS a, t.name AS b"),
]:
    case(case_id, query, GQL)
for number, query in enumerate(
    [
        "INSERT (:GyP {v: 1})-[:GYR]->(:GyQ {v: 2})-[:GYR]->(:GyP {v: 3})",
        "MATCH (s)((a:GyP)-[:GYR]->(b)){2}(t) DETACH DELETE s",
        "MATCH (n:GyP|GyQ) RETURN n.v AS v",
    ],
    start=61,
):
    case(f"GY{number}", query, GQL, "writes")
# GL: a condition of the last node of a path search that reads the path (wrong in ANY, an
#     error in the other searches, null in the body of a subquery).
for case_id, query in [
    ("GL1", "MATCH ANY (a)-[e:KNOWS]->(b WHERE e.w > 3) RETURN a.name AS a, b.name AS b"),
    ("GL2", "MATCH ANY SHORTEST (a)-[e:KNOWS]->(b WHERE e.w > 3) RETURN a.name AS a, b.name AS b"),
    ("GL3", "MATCH ANY (a)-[:KNOWS]->(m)-[:KNOWS]->(b WHERE m.w > 101) RETURN a.name AS a, b.name AS b"),
    ("GL4", "MATCH ANY (a)-[e:KNOWS]->(b {w: e.w + 100}) RETURN a.name AS a, b.name AS b"),
    ("GL5", "MATCH (a:Person) RETURN a.name AS a, COUNT { MATCH ANY (a)-[e:KNOWS]->(b WHERE e.w > 3) } AS b"),
    ("GL6", "MATCH (a:Person) RETURN a.name AS a, COUNT { MATCH ANY (a WHERE b.w > 101)-[:KNOWS]->(b) } AS b"),
    ("GL7", "MATCH ANY (a)-[e:KNOWS]->{1,2}(b WHERE size(e) = 2) RETURN a.name AS a, b.name AS b"),
]:
    case(case_id, query, GQL)
for number, query in enumerate(
    [
        "INSERT (d:GlD {v: 1})-[:GLR {w: 1}]->(b:GlB {v: 2}), (d)-[:GLR {w: 4}]->(b), (:GlD {v: 3})-[:GLR {w: 1}]->(b)",
        "MATCH (d:GlD) WHERE NOT EXISTS { MATCH ANY (d)-[e:GLR]->(b WHERE e.w = 4) } DETACH DELETE d",
        "MATCH (n:GlD|GlB) RETURN n.v AS v",
    ],
    start=8,
):
    case(f"GL{number}", query, GQL, "writes")
# HD: a variable, an alias or a column with the name of a property's variable and the
#     property (`a_age` beside `a.age`), which a group key, a sum or a sort read in its place.
for case_id, query in [
    ("HD1", "MATCH (a:Person) WITH a, 0 - a.age AS a_age ORDER BY a.age, a.name LIMIT 1 RETURN a.name AS a"),
    ("HD2", "MATCH (a:Person) WITH a, 0 - a.age AS a_age RETURN sum(a.age) AS s, sum(a_age) AS t"),
    ("HD3", "MATCH (a:Person) WITH a, 1 AS a_age RETURN a.age AS k, a_age AS o, count(*) AS n"),
    ("HD4", "MATCH (a:Person) RETURN a.name AS a, 0 - a.age AS a_age ORDER BY a.age, a.name LIMIT 2"),
    ("HD5", "MATCH (a_age:Person)-[:KNOWS]->(a:Person) WITH a_age, a ORDER BY a.age, a.name, a_age.name LIMIT 1 RETURN a.name AS a"),
]:
    ordered(case_id, query)
for case_id, query in [
    ("HD6", "SELECT a_name, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS a_name)) AS t GROUP BY a_name ORDER BY a.name"),
    ("HD7", "SELECT who, COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS who)) AS t GROUP BY who ORDER BY a.name"),
    ("HD8", "SELECT p.age AS x FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p AS p, p.name AS p_age)) AS t GROUP BY p"),
    ("HD9", "SELECT MIN(a.name) AS m, COUNT(DISTINCT a.age) AS n FROM GRAPH_TABLE (MATCH (a:Person) COLUMNS (a.name AS who, a.age AS a_name)) AS t"),
]:
    ordered(case_id, query, SQL)
# HE: the discrete percentile is the first value whose share of the values reaches it in Cypher
#     (`0.9` of five values is the fifth), where it was one below; GQL keeps position
#     `1 + p * (n - 1)`, cut off.
for number, percentile in enumerate(["0.0", "0.2", "0.21", "0.5", "0.9", "1.0"], start=1):
    case(f"HE{number}", f"UNWIND [1, 2, 3, 4, 5] AS x RETURN percentileDisc(x, {percentile}) AS v")
case("HE7", "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS a, percentileDisc(b.age, 0.75) AS v")
case("HE8", "UNWIND [1, 2, 3, 4, 5] AS x WITH percentileDisc(x, 0.5) AS p RETURN p / 2 AS half, p / 2.0 AS exact")
# HF: a path length in Cypher is an integer literal like any other; a lower bound past 32
#     bits is an error, where it was read as 1, and an upper one is no limit.
for number, length in enumerate(["0x2", "0o1..0x2", "4294967296", "4294967296..", "2..4294967296"], start=1):
    case(f"HF{number}", f"MATCH (a:Person)-[:KNOWS*{length}]->(b) RETURN a.name AS a, b.name AS b", CYPHER)
# HG: the alias of a pattern comprehension is no name for the items beside it, so a subquery
#     there has it for an element of its own.
for number, item in enumerate(
    ["COUNT { (a)-[x*1..2]->() }", "COUNT { MATCH (a)-->(x) }", "EXISTS { MATCH (a)-->(x) }", "size([(a)-->(x) | x.name])"],
    start=1,
):
    case(f"HG{number}", f"MATCH (a:Person) RETURN a.name AS a, {item} AS n, [(a)-->(b) | b.name] AS x", CYPHER)
# HC: `inf`, `infinity` and `nan` are the variable of that name where the query has one, and the
#     number where it has none.
for number, query in enumerate(
    [
        "MATCH (inf:Person) RETURN inf.name AS name, inf",
        "MATCH (p:Person) WITH p, p.age AS nan WHERE nan > 30 RETURN p.name AS name, nan AS age",
        "MATCH (p:Person) RETURN p.age AS inf ORDER BY inf DESC",
        "RETURN [infinity IN [1, 2] | infinity + 1] AS list, infinity AS number",
        "MATCH (p:Person) WHERE p.age < inf RETURN count(*) AS n, inf AS inf",
    ],
    start=1,
):
    case(f"HC{number}", query)
# HH: a name inside a repeated part of a pattern is the list of its elements, one per step (it was
#     the first or the last element, and an undefined variable between two nodes); where one element
#     is needed, or another clause binds the name, it is an error that says how to write it.
HH_PART = "MATCH (a:Person) ((x)-[e:KNOWS]->(y)){1,2} (b)"
for number, query in enumerate(
    [
        f"{HH_PART} RETURN a.name AS a, [n IN x | n.name] AS x, [n IN y | n.name] AS y, size(e) AS e",
        "MATCH (a:Person) ((x)-[:KNOWS]->(y)){1} (b) RETURN a.name AS a, x[0].name AS x, y[0].name AS y",
        "MATCH ((x)-[:KNOWS]->(y)){1,2} RETURN x.name AS x, y.name AS y",
        f"{HH_PART} RETURN x[0].name AS x",
        "MATCH ((x)-[:KNOWS]->(y)){1,2} RETURN count(x) AS n",
        f"{HH_PART} RETURN size(x) AS n",
        f"{HH_PART} RETURN count(e) AS n",
        "MATCH (x:Person) MATCH ((x)-[:KNOWS]->(y)){1,2} RETURN x.name AS x",
        "MATCH (x:Person) MATCH (x) (()-[:KNOWS]->(y)){1,2} () RETURN x.name AS x, y[-1].name AS y",
    ],
    start=1,
):
    case(f"HH{number}", query, GQL)
for number, columns in enumerate(["SIZE(x) AS x, SIZE(e) AS e", "x.name AS x"], start=10):
    case(f"HH{number}", f"SELECT * FROM GRAPH_TABLE ({HH_PART} COLUMNS ({columns})) AS t", SQL)
# HH12 on: a part of several edges repeated zero times is one node, which meets what the nodes
#     beside the part ask (it was asked the labels and maps of the part's own ends too)
HH_NONE = "((:Person {name: 'Alix'})-[:KNOWS]->()-[:KNOWS]->(:Person))"
for number, query in enumerate(
    [
        f"MATCH (s:Person) {HH_NONE}{{0,1}} (t) RETURN s.name AS s, t.name AS t",
        f"MATCH (s) {HH_NONE}{{0}} (t:Person) RETURN s.name AS s",
        f"MATCH (s) {HH_NONE}{{0,1}} (t:Person WHERE t.age > 30) RETURN s.name AS s, t.name AS t",
        f"MATCH (s:Person) OPTIONAL MATCH (s) {HH_NONE}{{0}} (t) RETURN s.name AS s, t IS NULL AS missing",
    ],
    start=12,
):
    case(f"HH{number}", query, GQL)
case(
    "HH16",
    f"SELECT * FROM GRAPH_TABLE (MATCH (s:Person) {HH_NONE}{{0,1}} (t) COLUMNS (s.name AS s, t.name AS t)) AS g",
    SQL,
)
# HH17: an aggregate over a property of the nodes is an error; HH18: its way out, as in 0.6.4
case("HH17", "MATCH ((x)-[:KNOWS]->(y)){1,2} RETURN count(DISTINCT y.name) AS n", GQL)
case("HH18", "MATCH (s) ((x)-[:KNOWS]->(y)){1,2} (t) RETURN count(DISTINCT t.name) AS n", GQL)
# HH19: an edge with {1} of its own is a list in the WHERE of its part; HH20 and HH21: its property
#     there is that of the one edge, as in 0.6.4
case("HH19", "MATCH ((x)-[e:KNOWS]->{1}(y) WHERE size(e) = 1){1,2} RETURN count(*) AS n", GQL)
case("HH20", "MATCH ((x)-[e:KNOWS]->{1}(y) WHERE e.w > 1){1,2} RETURN count(*) AS n", GQL)
case("HH21", "MATCH ((x)-[e:KNOWS]->{1}(y) WHERE e.w > 1) RETURN x.name AS x, y.name AS y", GQL)
# HH22: the same edge under an index that is no literal and in a function over elements; HH23: such
#     a function over what an expression yields
case(
    "HH22",
    "MATCH ((x)-[e:KNOWS]->{1}(y) WHERE e['' || 'w'] > 1 AND SAME(e, e) AND ALL_DIFFERENT(x, y, e)) "
    "RETURN x.name AS x, y.name AS y",
    GQL,
)
case(
    "HH23",
    "MATCH (x)-[e:KNOWS]->(y) RETURN SAME(startNode(e), x) AS s, "
    "ALL_DIFFERENT(startNode(e), endNode(e)) AS d, count(*) AS n",
    GQL,
)
# HI: a node beside a repeated part that holds another one: without a condition it changes nothing
#     (HI1), and its label, which was left out, is an error (HI2)
for number, label in enumerate(["", ":City"], start=1):
    case(f"HI{number}", f"MATCH (s{label}) ((()-[:KNOWS]->()){{2}}){{1}} (t) RETURN count(*) AS n", GQL)
# GS: ORDER BY of a variable the RETURN renames (#857, 0.6.5; the rows stayed unsorted, or an
#     internal error), and of a new column beside a variable of the input
for number, query in enumerate(
    [
        "RETURN x AS y ORDER BY -x LIMIT 2",
        "RETURN x AS y ORDER BY x",
        "RETURN x AS y ORDER BY x + y",
        "RETURN x AS y, x AS z ORDER BY x DESC",
        "RETURN -x AS x, x AS o ORDER BY x",
        "WITH x, -10 * x AS z RETURN x AS z, z AS x ORDER BY x",
        "WITH x, -10 * x AS z RETURN x AS y ORDER BY y + z",
        "WITH x, 0 AS z RETURN -x AS x ORDER BY x + z",
        "RETURN DISTINCT x AS y ORDER BY -x",
        "RETURN x AS y, count(*) AS c ORDER BY -x",
        "WITH x AS y ORDER BY -x LIMIT 1 RETURN y",
    ],
    start=1,
):
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        ordered(f"GS{number + first}", f"UNWIND [2, 1, 3] AS x {query}", language)
# GS41 on: a subquery as the key (#868 and #857, 0.6.5): under a LIMIT, and after a WITH that
#     renames its variable or leaves it out, it was not this row's
GS_OUT = "COUNT { MATCH (n)-[:KNOWS]->() }"
for number, query in enumerate(
    [
        f"MATCH ()-[r:KNOWS]->(n) RETURN type(r) AS t, r.since AS s, n.name AS a ORDER BY {GS_OUT} DESC, a, s LIMIT 3",
        f"MATCH (n:Person) RETURN n.name AS a, n.age AS b ORDER BY {GS_OUT} DESC, a LIMIT 2",
        f"MATCH (n:Person) WITH n AS m ORDER BY {GS_OUT} DESC, m.name RETURN m.name AS a",
        f"MATCH (n:Person) WITH n.name AS a ORDER BY {GS_OUT} DESC, a LIMIT 2 RETURN a",
        f"MATCH (n:Person) WITH n.name AS a ORDER BY abs({GS_OUT} - 1), a RETURN a",
        "MATCH (n:Person) WITH n.name AS a ORDER BY EXISTS { MATCH (x:Person) WHERE x.age > n.age }, a RETURN a",
    ],
    start=41,
):
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        ordered(f"GS{number + first}", query, language)

# GS71 on: a subquery in a WHERE after the ORDER BY, SKIP or LIMIT of a WITH (0.6.5): GS71 to
#     GS73 and GS78 name a variable the WITH drops, which was a new one and is now undefined
GS_TO = "MATCH (n:Person)-[:KNOWS]->(m:Person)"
GS_OF = "WHERE EXISTS { MATCH (n {name: 'Alix'})-[:KNOWS]->() } RETURN m.name AS a"
for number, query in enumerate(
    [
        f"WITH m ORDER BY m.name {GS_OF}",
        f"WITH m SKIP 0 {GS_OF}",
        f"WITH m LIMIT 99 {GS_OF}",
        f"WITH n, m ORDER BY m.name {GS_OF}",
        f"WITH m {GS_OF}",
        "WITH m ORDER BY m.name WHERE EXISTS { MATCH (m)-[:KNOWS]->(z) } RETURN m.name AS a",
        "WITH m, count(*) AS c ORDER BY m.name WHERE EXISTS { MATCH (n)-[:KNOWS]->(m) } RETURN m.name AS a, c",
        f"WITH DISTINCT m ORDER BY m.name {GS_OF}",
    ],
    start=71,
):
    case(f"GS{number}", f"{GS_TO} {query}", CYPHER)

# GS79 on: a subquery in the ORDER BY of a RETURN DISTINCT that reads a variable it does not return
#     (0.6.5; a result came once for each value of the key)
for number, query in enumerate(
    [
        f"RETURN DISTINCT m.city AS a ORDER BY {GS_OUT}, a",
        f"RETURN DISTINCT m.city AS a ORDER BY {GS_OUT}, a LIMIT 2",
        f"RETURN DISTINCT m.name AS a ORDER BY {GS_OUT} DESC, a",
    ],
    start=79,
):
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        ordered(f"GS{number + first}", f"{GS_TO} {query}", language)

# GR: an item that reads an alias of its own clause (#859, 0.6.5; null, or an internal error; now
#     an undefined variable), and what does read the aliases
for number, query in enumerate(
    [
        "RETURN 1 AS a, a + 1 AS b",
        "RETURN 1 AS a, a AS b",
        "RETURN 1 AS a, [x IN [1] | x + a] AS b",
        "WITH 1 AS a, a > 0 AS b WHERE b RETURN count(*) AS c",
        "RETURN count(*) AS n, sum(n) AS s",
        "WITH 5 AS a RETURN 1 AS a, a + 1 AS b",
        "WITH 1 AS a, 2 AS b RETURN b AS a, a AS b",
        "UNWIND [1, 2] AS x WITH x AS a WHERE a > 1 AND x > 1 RETURN a",
    ],
    start=1,
):
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        case(f"GR{number + first}", query, language)
case("GR9", "LET a = 1, b = a + 1 RETURN b", GQL)
case("GR10", "UNWIND [1, 1, 2] AS x RETURN x AS k, count(*) AS c, c + 1 AS d GROUP BY k", GQL)
case("GR29", "UNWIND [1] AS x WITH *, x AS y, y + 1 AS z RETURN z", CYPHER)

# HA: a misspelled variable in a subquery (0.6.5; null in Cypher, so every row stayed, and an
#     internal error in GQL; now an undefined variable), and the same with the right name
for number, name in enumerate(["persn", "person"], start=1):
    ordered(
        f"HA{number}",
        "MATCH (person:Person) WHERE NOT EXISTS { MATCH (q:Person) "
        f"WHERE q.age > {name}.age }} RETURN person.name AS name ORDER BY name",
    )

# GQ: a map projection of null is null (0.6.5, #861), not a map of nulls (GQ1 to GQ4). A property the
#     node lacks is a null entry, as before (GQ5)
for case_id, items in [
    ("GQ1", "k {.name} AS f"),
    ("GQ2", "k {.*, x: 1} AS f"),
    ("GQ3", "size(collect(k {.name})) AS f"),
    ("GQ4", "n {.name, friend: k {.name}} AS f"),
    ("GQ5", "n {.name, .missing} AS f"),
]:
    case(case_id, f"MATCH (n:Person) OPTIONAL MATCH (n)-[:KNOWS]->(k) RETURN {items}", CYPHER)

# HB: a list of numbers equals the vector it would be stored as (0.6.5), where the two never met (HB1
#     to HB4). A list of another length or with another number still differs (HB5)
for case_id, query in [
    ("HB1", "RETURN [0.1, 0.6] = vector([0.1, 0.6]) AS a, [0.1, 0.6] <> vector([0.1, 0.6]) AS b"),
    ("HB2", "RETURN vector([1.0, 2.0]) IN [[1, 2]] AS a, [1, 2] IN [vector([1.0, 2.0])] AS b"),
    ("HB3", "MATCH (d:Doc) WHERE d.emb = [0.8, 0.6] RETURN d.name AS name"),
    ("HB4", "MATCH (d:Doc {emb: [0.8, 0.6]}) RETURN d.name AS name"),
    ("HB5", "RETURN [0.1, 0.5] = vector([0.1, 0.6]) AS a, [0.1, 0.6, 1.0] = vector([0.1, 0.6]) AS b"),
]:
    case(case_id, query, BOTH, "search")

# HC: a node or an edge that a CALL body returns under an ORDER BY of something it does not return
#     (#886, 0.6.5; it was its record, equal to no node)
HC_IN = "MATCH (n:Person)-[r:KNOWS]->(m:Person)"
for number, query in enumerate(
    [
        f"CALL {{ {HC_IN} RETURN m ORDER BY n.name, m.name LIMIT 1 }} RETURN labels(m) AS l, m.name AS a",
        f"CALL {{ {HC_IN} RETURN m ORDER BY n.name, m.name LIMIT 2 }} MATCH (m)-[:KNOWS]->(x) RETURN x.name AS a",
        f"CALL {{ {HC_IN} RETURN m ORDER BY n.name, m.name LIMIT 1 }} MATCH (z:Person) WHERE z <> m RETURN z.name AS a",
        f"CALL {{ {HC_IN} RETURN DISTINCT m ORDER BY {GS_OUT} DESC }} RETURN labels(m) AS l, m.name AS a",
        f"CALL {{ {HC_IN} RETURN [m] AS ms ORDER BY n.name, m.name LIMIT 1 }} MATCH (z:Person) RETURN z.name AS a, z IN ms AS b",
        f"CALL {{ {HC_IN} RETURN r ORDER BY n.name, m.name LIMIT 1 }} RETURN type(r) AS t, r.since AS s",
        f"CALL {{ {HC_IN} RETURN m ORDER BY m.name LIMIT 1 }} RETURN labels(m) AS l, m.name AS a",
    ],
    start=1,
):
    for language, first in [(GQL, 0), (CYPHER, 20)]:
        case(f"HJ{number + first}", query, language)
# HJ31 on: a UNION in a Cypher CALL body whose sides do not all have a RETURN (0.6.5; it passed on
# the variables of the side without one)
case("HJ31", "CALL { MATCH (m:Person {name: 'Alix'}) RETURN m UNION ALL MATCH (m:Person) } RETURN m.name AS a", CYPHER)
case("HJ32", "CALL { RETURN 'Q' AS label UNION ALL CALL grafeo.labels() YIELD label } RETURN label", CYPHER)
case("HJ35", "CALL { CALL grafeo.labels() YIELD label UNION ALL RETURN 'Q' AS label } RETURN label", CYPHER)
case("HJ36", "MATCH (a:Person {name: 'Alix'}) CALL (a) { RETURN a.name AS label UNION ALL CALL grafeo.labels() YIELD label } RETURN label", CYPHER)
# HJ33 on: such an ORDER BY reads the id that only the record has (#882, 0.6.5)
for number, language in [(33, GQL), (34, CYPHER)]:
    case(f"HJ{number}", "CALL { MATCH (n:Person) RETURN n AS m ORDER BY m._id DESC LIMIT 1 } RETURN m.name AS a", language)
# HJ8 on: the same for a node or an edge that a VALUE subquery gives, with or without an ORDER BY
HC_FIRST = "RETURN m ORDER BY m.name LIMIT 1"
for number, query in enumerate(
    [
        "LET m = VALUE { MATCH (x:Person {name: 'Gus'}) RETURN x } RETURN labels(m) AS l, m.name AS a",
        "LET m = VALUE { MATCH (x:Person {name: 'Gus'}) RETURN x } MATCH (z:Person) WHERE z <> m RETURN z.name AS a",
        f"MATCH (n:Person) LET v = VALUE {{ MATCH (n)-[:KNOWS]->(m) {HC_FIRST} }} RETURN n.name AS a, labels(v) AS l, v.name AS b",
        f"MATCH (n:Person) RETURN n.name AS a, VALUE {{ MATCH (n)-[:KNOWS]->(m) {HC_FIRST} }} AS v",
        "LET e = VALUE { MATCH ()-[r:KNOWS]->() RETURN r ORDER BY r.since LIMIT 1 } RETURN type(e) AS t, e.since AS s",
    ],
    start=8,
):
    case(f"HJ{number}", query, GQL)
# HJ28 on: a pattern comprehension in a WHERE (0.6.5; its nodes and edges were records)
case("HJ28", "MATCH (n:Person {name: 'Alix'}) MATCH (z:Person) WHERE z IN [(n)-[:KNOWS]->(x) | x] RETURN z.name AS a", CYPHER)
case("HJ29", "MATCH (n:Person {name: 'Alix'}) MATCH (z:Person) WHERE NOT z IN [(n)-[:KNOWS]->(x) | x] RETURN z.name AS a", CYPHER)
case("HJ30", "MATCH (n:Person {name: 'Alix'}) MATCH ()-[z:KNOWS]->() WHERE z IN [(n)-[r]->() | r] RETURN z.since AS s", CYPHER)
# HJ37 on: a node a stored procedure yields is that node, also in a list (0.6.5)
for number, query in enumerate(
    [
        "CALL gus() YIELD q MATCH (z:Person) WHERE z <> q RETURN z.name AS a",
        "CALL gus_list() YIELD q MATCH (z:Person) WHERE NOT z IN q RETURN z.name AS a",
        "CALL gus() YIELD q RETURN q",
        "CALL gus()",
    ]
):
    case(f"HJ{37 + 2 * number}", query, GQL, "procedures")
    case(f"HJ{38 + 2 * number}", query, CYPHER, "procedures")
case("HJ45", "MATCH (q:Person) RETURN q EXCEPT CALL gus()", GQL, "procedures")
case("HJ46", "MATCH (q:Person) RETURN q UNION CALL gus() YIELD q", CYPHER, "procedures")
# GU: two \u escapes that hold a surrogate pair are one character (0.6.5, #858; they stayed text), half
#     a pair and a sign stay text, and Gremlin reads \u at all
for number, text in enumerate(
    [r"\ud83d\ude00", r"\ud83d", r"\ud83d\n", r"\ud83d\ud83d\ude00", r"\ude00\ud83d", r"\u+041", r"C:\usr\tmp"], start=1
):
    case(f"GU{number}", f"RETURN '{text}' AS t, size('{text}') AS n")
case("GU8", r"SELECT * FROM GRAPH_TABLE (MATCH (n:Person {name: 'Gus'}) COLUMNS ('\ud83d\ude00' AS t))", SQL)
case("GU9", r"g.addV('GuText').property('t', 'caf\u00e9 \ud83d\ude00 \u00').values('t')", GREMLIN, "writes")
case("GU10", "g.V().hasLabel('GuText').values('t')", GREMLIN, "writes")

# HN: a comment without its end hid the rest of the query, and Cypher read a relationship without the
#     end of its arrow as either direction; both are syntax errors (0.6.5, #881). HN4 and HN5 are right
case("HN1", "MATCH (n:Person) RETURN n.name AS n ORDER BY n /* LIMIT 1")
case("HN2", "SELECT * FROM GRAPH_TABLE (MATCH (n:Person) COLUMNS (n.name AS n)) /* LIMIT 1", SQL)
case("HN3", "MATCH (a:Person)-[r:KNOWS](b) RETURN a.name AS a, b.name AS b", CYPHER)
case("HN4", "MATCH (n:Person) RETURN n.name AS n ORDER BY n /* LIMIT 1 */")
case("HN5", "MATCH (a:Person)-[r:KNOWS]-(b) RETURN a.name AS a, b.name AS b", CYPHER)

# HP: an EXISTS whose body names the row's variable in its OPTIONAL MATCH or on one side of a union
#     only holds for every row the body gives (0.6.5, #870). HP3, HP4 and HP9 are right
HP_BODY = "MATCH (b:Person) OPTIONAL MATCH (b)-[:KNOWS]->(a)"
HP_UNION = "MATCH ((b:Person)-[:KNOWS]->(a) | (b:Person {name: 'Gus'}))"
case("HP1", f"MATCH (a:Person) WHERE EXISTS {{ {HP_BODY} }} RETURN a.name AS a ORDER BY a")
case("HP2", f"MATCH (a:Person) WHERE NOT EXISTS {{ {HP_BODY} }} RETURN a.name AS a ORDER BY a")
case("HP3", f"MATCH (a:Person) RETURN a.name AS a, COUNT {{ {HP_BODY} }} AS n ORDER BY a")
case("HP4", "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:LIVES_IN]->(c) } RETURN a.name AS a ORDER BY a")
case("HP5", f"MATCH (a:Person) WHERE EXISTS {{ {HP_UNION} }} RETURN a.name AS a ORDER BY a", GQL)
case("HP6", f"MATCH (a:Person) WHERE NOT EXISTS {{ {HP_UNION} }} RETURN a.name AS a ORDER BY a", GQL)
case("HP7", f"MATCH (a:Person) RETURN a.name AS a, COUNT {{ {HP_UNION} }} AS n ORDER BY a", GQL)
case("HP8", "MATCH (a:Person) WHERE EXISTS { MATCH (x:Person) ((y)-[:KNOWS]->()-[:KNOWS]->(z)){1,1} (c) WHERE c.name = a.name } RETURN a.name AS a ORDER BY a", GQL)
case("HP9", "MATCH (a:Person) WHERE EXISTS { MATCH ((b:Person)-[:KNOWS]->(a) | (a)-[:KNOWS]->(b:Person)) } RETURN a.name AS a ORDER BY a", GQL)

# GO: the WHERE after the last MATCH of a subquery, an OPTIONAL one, decides which matches count and
#     keeps every row of the body (0.6.5; in GQL it filtered them). GO4 ends with a plain MATCH
GO_BODY = "MATCH (n) OPTIONAL MATCH (n)-[:KNOWS]->(b)"
case("GO1", f"MATCH (n:Person) RETURN n.name AS n, COUNT {{ {GO_BODY} WHERE b.age > 30 }} AS m ORDER BY n")
case("GO2", f"MATCH (n:Person) RETURN n.name AS n, COUNT {{ {GO_BODY} WHERE b.age > n.age }} AS m ORDER BY n")
case("GO3", f"MATCH (n:Person) WHERE NOT EXISTS {{ {GO_BODY} WHERE b.age > 30 }} RETURN n.name AS n ORDER BY n")
case("GO4", f"MATCH (n:Person) WHERE EXISTS {{ {GO_BODY} MATCH (n)-[:KNOWS]->(c) WHERE c.age > 30 }} RETURN n.name AS n ORDER BY n")

# HJ47 on: `WITH DISTINCT *` compares the variables of the statement, not the columns of its unnamed
# nodes and edges (#873, 0.6.5)
for number, query in enumerate(
    [
        "MATCH (a:Person)-[:KNOWS]->() WITH DISTINCT * RETURN a.name AS name",
        "MATCH (a:Person)-[:KNOWS]->(b) WITH DISTINCT * RETURN a.name AS a, b.name AS b",
        "MATCH p = (a:Person)-[:KNOWS]->() WITH DISTINCT * RETURN a.name AS name, length(p) AS l",
        "MATCH (:Person)-[:KNOWS]->() WITH DISTINCT * RETURN count(*) AS c",
        "MATCH (_a:Person)-[:KNOWS]->() WITH DISTINCT * RETURN _a.name AS name",
        "UNWIND [1, 2, 2] AS _x WITH DISTINCT * RETURN _x AS x",
    ],
    start=47,
):
    case(f"HJ{number}", query)
case("HJ53", "MATCH (a:Person)-[:KNOWS]->() RETURN DISTINCT * NEXT RETURN a.name AS name", GQL)
case("HJ54", "MATCH (a:Person)-[:KNOWS*1..2]-() WITH DISTINCT * RETURN a.name AS name", CYPHER)
# HJ60 on: no name in a repeated pattern tells its rows apart, and a body gives its columns
# whether they have an alias or not
case("HJ60", "MATCH (a:Person) (()-[:KNOWS]->()){2} (b) WITH DISTINCT * RETURN a.name AS a, b.name AS b", GQL)
case("HJ61", "CALL { MATCH (n:Person) RETURN [(n)-[:KNOWS]->(m) | m.name] } WITH DISTINCT * RETURN count(*) AS c", CYPHER)
case("HJ62", "CALL { MATCH (n:Person) RETURN n.name } WITH DISTINCT * RETURN count(*) AS c", CYPHER)

# HJ55 on: a `*` gives a variable whose name starts with `_` (0.6.5)
case("HJ55", "MATCH (_a:Person)-[:KNOWS]->() RETURN *")
case("HJ56", "UNWIND [1, 2, 2] AS _x RETURN DISTINCT *")
case("HJ57", "CALL { UNWIND [1, 2, 2] AS _x RETURN DISTINCT * } RETURN count(*) AS c")
case("HJ58", "UNWIND [1, 2, 2] AS _x WITH *, count(*) AS c RETURN _x AS x, c", CYPHER)
case("HJ59", "MATCH p = (a:Person)-[:KNOWS]->() RETURN * // _path_length_p _anon_0 _anon_edge_0")
# HJ63 on: a `*` gives a column a body returns without an alias (0.6.5)
case("HJ63", "CALL { CALL { MATCH (n:Person) RETURN n.age + 1 } RETURN DISTINCT * } RETURN *")
case("HJ64", "CALL { CALL { MATCH (n:Person) RETURN n.age } RETURN * } RETURN count(*) AS c")
case("HJ65", "CALL { MATCH (n:Person) RETURN n.age } RETURN *, count(*) AS c", CYPHER)
case("HJ66", "CALL { MATCH (n:Person) RETURN [(n)-[:KNOWS]->(m) | m.name][0] } RETURN *", CYPHER)
case("HJ67", "CALL { MATCH (:Person) RETURN * } CALL { MATCH (c:City) RETURN c.name AS v } RETURN count(*) AS c")
case("HJ68", "CALL { MATCH (:Person) RETURN * } CALL (*) { MATCH (c:City) RETURN c.name AS v } RETURN count(*) AS c", CYPHER)
case("HJ69", "CALL { MATCH (:Person) RETURN * } OPTIONAL CALL { MATCH (c:City) RETURN c.name AS v } RETURN count(v) AS c", GQL)
case("HJ70", "CALL { MATCH (:Person) RETURN * } WITH * CALL { MATCH (c:City) RETURN count(c) AS v } RETURN v")
# HJ71 on: a sort key `p.age` beside a new column `p` reads the column, and one that repeats an item
# that item (0.6.5; a column without properties left the rows unsorted or to the variable)
for number, query in enumerate(
    [
        "MATCH (p:Person) WITH p.name AS p ORDER BY p.age RETURN p",
        "MATCH (p:Person) WITH p.name AS p, p.age AS age ORDER BY p.age + 0, p RETURN p",
        "MATCH (p:Person) WITH p.name AS p, p.age AS age ORDER BY p.age, p LIMIT 1 RETURN p",
        "MATCH (p:Person) WITH p.name AS n, {age: -p.age} AS p ORDER BY p.age, n RETURN n",
        "MATCH (p:Person) WITH p.name AS n, {x: 1} AS p ORDER BY p.age, n RETURN n",
        "MATCH (p:Person) RETURN p.name AS p ORDER BY p.age + 0",
        "MATCH (p:Person) RETURN p.name AS p, count(*) AS c ORDER BY p.age",
        "MATCH (p:Person) RETURN {x: 1} AS p, p.name AS n ORDER BY p.age, n",
        "CALL { MATCH (p:Person) RETURN p.name AS p ORDER BY p.name LIMIT 1 } RETURN p",
        "CALL { MATCH (p:Person) RETURN p.name AS p ORDER BY p.age LIMIT 1 } RETURN p",
    ],
    start=71,
):
    case(f"HJ{number}", query)
case("HJ81", "MATCH (p:Person) LET p = p.name ORDER BY p.age RETURN p", GQL)
case("HJ82", "MATCH (p:Person) WITH p.name AS p ORDER BY p {.age} RETURN p", CYPHER)
case("HJ83", "MATCH (p:Person) RETURN p.name AS n, count(*) AS p ORDER BY p.age")
case("HJ84", "MATCH (p:Person) RETURN p.name AS n, p.age AS a, count(*) AS p ORDER BY p.age, n")
case("HJ85", "MATCH (q:Person)-[:KNOWS]->(p:Person) RETURN q.name AS p, q.age AS a ORDER BY p.age, a LIMIT 1")
case("HJ86", "MATCH (p:Person) WITH p, 0 - p.age AS `p.age` WITH p.name AS p, `p.age` AS z ORDER BY p.age RETURN p")
case("HJ87", "MATCH (p:Person) WITH p, 0 - p.age AS `p.age` WITH p.name AS p, `p.age` AS z, p.age AS a ORDER BY p.age, p LIMIT 1 RETURN p")
# A sort before NEXT reads its keys as at the end of a statement; HJ90 and HJ91 are an error now
case("HJ88", "MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN q AS p ORDER BY p.age + 0, p.name LIMIT 1 NEXT RETURN p.name AS n", GQL)
case("HJ89", "MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN coalesce(q, null) AS p ORDER BY p.age, p.name LIMIT 1 NEXT RETURN p.name AS n", GQL)
case("HJ90", "MATCH (p:Person) RETURN p.name AS p ORDER BY p.age + 0 LIMIT 1 NEXT RETURN p", GQL)
case("HJ91", "MATCH (p:Person) RETURN p.name AS p ORDER BY p.age LIMIT 1 NEXT RETURN p", GQL)
case("HJ92", "UNWIND [1] AS z CALL (z) { MATCH (p:Person) WITH p.name AS p, count(*) AS c ORDER BY p.age LIMIT 1 RETURN p } RETURN p")
case("HJ139", "MATCH (p:Person) RETURN p.age AS p ORDER BY COUNT { (p)-[:KNOWS]->() }, p")
case("HJ140", "SELECT p FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS p)) ORDER BY p.age LIMIT 1", SQL)
# The WHERE of an aggregating WITH reads the WITH's columns; HJ97 and HJ98 are right in 0.6.4
case("HJ93", "MATCH (p:Person)-[:KNOWS]->(q:Person) WITH p.name AS name, p.age - 28 AS k, count(*) AS c WHERE k < c RETURN name, k, c")
case("HJ94", "MATCH (p:Person)-[:KNOWS]->(q:Person) WITH p AS q, q AS p, count(*) AS c WHERE p.age > c + 27 RETURN p.name AS p, q.name AS q")
case("HJ95", "MATCH (p:Person) WITH p.age AS age, count(*) AS c WHERE p.age > c RETURN age, c")
case("HJ96", "MATCH (p:Person) WITH p.age AS age, count(*) AS c WHERE age = 25 OR c > age RETURN age, c")
case("HJ97", "MATCH (p:Person)-[:KNOWS]->(q:Person) WITH p AS q, count(*) AS c WHERE p.age > c + 27 RETURN q.name AS q, c")
case("HJ98", "MATCH (p:Person)-[:KNOWS]->(q:Person) WITH p, count(*) AS c WHERE c > 1 AND p.age > c RETURN p.name AS p, c")
# A condition behind a comma that reads the row around it, where the name was null (0.6.5)
case("HJ99", "MATCH (d:Person) RETURN d.name AS n, COUNT { MATCH (c), () (()-[k WHERE d.name = 'Alix']->()-[]->()){2} (c) } AS m ORDER BY n", GQL)
case("HJ100", "MATCH (d:Person) OPTIONAL MATCH (c), () (()-[k WHERE d.name = 'Alix']->()-[]->()){1,2} (c) RETURN d.name AS n, count(c) AS m ORDER BY n", GQL)
case("HJ101", "MATCH (d:Person) RETURN d.name AS n, COUNT { MATCH (c), ((x WHERE d.name = 'Alix')-[]->(c) | (x WHERE d.name = 'Alix')<-[]-(c)) } AS m ORDER BY n", GQL)
# The WHERE of a CALL ... YIELD reads the row before the CALL (0.6.5)
case("HJ141", "MATCH (n:Person) CALL grafeo.labels() YIELD label WHERE label = 'City' AND EXISTS { MATCH (n)-[:LIVES_IN]->(y) } RETURN n.name AS n, label", GQL)
case("HJ142", "MATCH (n:Person) CALL grafeo.labels() YIELD label WHERE label = 'City' AND n.age > 30 RETURN n.name AS n, label", GQL)
case("HJ143", "MATCH (n:Person) OPTIONAL CALL grafeo.labels() YIELD label WHERE label = 'City' AND EXISTS { MATCH (n)-[:LIVES_IN]->(y) } RETURN n.name AS n, label", GQL)
# A sort key that is not returned, with a LIMIT, is read before the items (#890); the rows are those of 0.6.4
case("HJ102", "MATCH (p:Person) RETURN p.name AS name ORDER BY p.age, p.name LIMIT 2")
case("HJ103", "MATCH (p:Person) RETURN p.name ORDER BY p.age DESC, p.name SKIP 1 LIMIT 2")
# A name of the row that holds no node where a subquery's pattern uses it as one: an error (0.6.5;
#     it matched nothing). A plain MATCH of it (HJ109) finds nothing (it kept the row). HJ107 and
#     HJ108 are what to write for a list of nodes and other items, right before too
case("HJ104", "MATCH (p:Person) LET d = p.age RETURN p.name AS n, EXISTS { MATCH (d:Person) } AS e ORDER BY n", GQL)
case("HJ105", "MATCH (p:Person) WITH p, p.age AS d WHERE NOT EXISTS { MATCH (d)-[]->() WHERE d.name = 'Gus' } RETURN p.name AS n ORDER BY n")
case("HJ106", "MATCH (p:Person) UNWIND [p, 5] AS x WITH x WHERE EXISTS { MATCH (x:Person) } RETURN x.name AS n ORDER BY n")
case("HJ107", "MATCH (p:Person) UNWIND [p, 5] AS x WITH x WHERE x:Person RETURN x.name AS n ORDER BY n")
case("HJ108", "MATCH (p:Person) UNWIND [p, 5] AS x WITH x WHERE x IS TYPED INTEGER OR (NOT x IS TYPED INTEGER AND EXISTS { MATCH (x)-[]->()-[]->() }) RETURN count(*) AS n", GQL)
case("HJ109", "MATCH (p:Person) WITH p, p.age AS d MATCH (d) RETURN p.name AS n ORDER BY n")
# The same names where a condition or an import keeps the value from the pattern: right before too
case("HJ110", "MATCH (p:Person) UNWIND [p, 5] AS x MATCH (x {name: 'Alix'}) RETURN x.name AS n")
case("HJ111", "MATCH (p:Person) UNWIND [p, 5] AS x CALL { WITH x WITH x WHERE x:Person MATCH (x)-[]->(y) RETURN y.name AS m } RETURN x.name AS n, m ORDER BY n, m", CYPHER)
case("HJ112", "MATCH (p:Person) FOR x IN [p, 5] CALL (x) { FILTER NOT x IS TYPED INTEGER MATCH (x)-[]->(y) RETURN y.name AS m } RETURN x.name AS n, m ORDER BY n, m", GQL)
case("HJ113", "WITH 2 AS d CALL { WITH d RETURN 'two' AS n UNION ALL MATCH (d:Person) RETURN d.name AS n } RETURN n ORDER BY n", CYPHER)
# A condition on another name of the row lets the value come to the pattern: an error too
case("HJ114", "MATCH (p:Person) FOR x IN [p, 5] CALL (x, p) { FILTER p.age > 0 MATCH (x:Person) RETURN count(*) AS c } RETURN p.name AS n, c ORDER BY n, c", GQL)
# After a call without YIELD a name used again is the same edge, and a column of the call with the name of a variable is not
# read for it (0.6.5; every pair of edges was counted, and the label was read)
case("HJ129", "CALL grafeo.labels() MATCH (a:Person)-[e:KNOWS]->(b) MATCH (c)-[e:KNOWS]->(d) RETURN count(*) AS c")
case("HJ130", "MATCH (label:Person {name: 'Alix'}) CALL grafeo.labels() RETURN DISTINCT label.name AS name")
case("HJ131", "CALL grafeo.labels() MATCH (label:Person {name: 'Alix'}) RETURN DISTINCT label.name AS name")
# One name for two of a node, an edge and a path in a subquery's pattern, and a name of the row
#     that holds no edges as a longer edge: an error, as in a plain MATCH (0.6.5; it ran, and a
#     longer edge matched nothing). HJ121 to HJ123 are right. HJ171 to HJ174: the same in a CALL
#     body, a path search and beside a repeated part
case("HJ115", "MATCH (p:Person) WHERE NOT EXISTS { MATCH (k)-[k:KNOWS]->{1,2}(b) } RETURN p.name AS n ORDER BY n", GQL)
case("HJ116", "MATCH (p:Person) WHERE NOT EXISTS { (k)-[k:KNOWS*1..2]->(b) } RETURN p.name AS n ORDER BY n", CYPHER)
case("HJ117", "MATCH (p:Person) RETURN p.name AS n, COUNT { MATCH ()-[p:KNOWS]->(b) } AS m ORDER BY n")
case("HJ118", "MATCH (p:Person) RETURN p.name AS n, size([(p)-[p:KNOWS*1..2]->(b) | b.name]) AS m ORDER BY n", CYPHER)
case("HJ119", "MATCH (p:Person) WHERE EXISTS { MATCH q = (q)-[:KNOWS]->(b) } RETURN p.name AS n ORDER BY n")
case("HJ120", "MATCH (p:Person) WHERE EXISTS { MATCH p = (p)-[:KNOWS]->(b) } RETURN p.name AS n ORDER BY n")
case("HJ121", "MATCH (p:Person) RETURN p.name AS n, COUNT { MATCH p = (a)-[:KNOWS]->(b) } AS m ORDER BY n")
case("HJ122", "MATCH (a)-[d:KNOWS]->{2}(b) RETURN a.name AS n, b.name AS o, COUNT { MATCH (a)-[d:KNOWS]->{1,2}(c) } AS m ORDER BY n, o, m", GQL)
case("HJ123", "MATCH (p:Person)-[r:KNOWS]->(q) WITH p, [r] AS d RETURN p.name AS n, COUNT { MATCH (p)-[d:KNOWS*1..2]->(c) } AS m ORDER BY n, m", CYPHER)
case("HJ171", "MATCH (p:Person) LET d = p.age CALL (d) { FILTER d > 0 MATCH ()-[d:KNOWS]->{1,2}() RETURN count(*) AS c } RETURN p.name AS n, c ORDER BY n", GQL)
case("HJ172", "MATCH (a:Person)-[r:KNOWS]->(b) WITH a, b, [r] AS d MATCH p = shortestPath((a)-[d:KNOWS*]->(b)) RETURN count(*) AS c", CYPHER)
case("HJ173", "MATCH p = (a:Person) ((x)-[:KNOWS]->(p)){1,2} (b) RETURN a.name AS n, length(p) AS m ORDER BY n, m", GQL)
case("HJ174", "MATCH (v:Person) WHERE NOT EXISTS { MATCH (c) ((x)-[:KNOWS]->(p)){1,2} (d) MATCH p = (v)-[:KNOWS]->(b) } RETURN v.name AS n ORDER BY n", GQL)

# HS: an aggregate with the name of a grouped variable, and a quoted alias that reads like the key
#     (0.6.5, #877; both columns had the aggregate's value). HS5 is right
case("HS1", "MATCH (n:Person) RETURN n.age AS a, count(*) AS `n.age` ORDER BY a")
case("HS2", "UNWIND [5, 5, 7] AS x RETURN x AS y, count(*) AS x ORDER BY y")
case("HS3", "MATCH (n:Person) WITH n AS a, count(*) AS n RETURN a.name AS name, n ORDER BY name")
case("HS4", "MATCH (n:Person) WITH n, null AS `*` RETURN count(`*`) AS c")
case("HS5", "UNWIND [5, 5, 7] AS x RETURN x + 1 AS y, count(*) AS x ORDER BY y")
case("HS6", "WITH 1 AS a, 2 AS `*` RETURN `*`")

# HT: the types Cypher's ALTER CURRENT GRAPH TYPE writes with properties are rules (0.6.5): those
#     of an edge pattern's ends (HT1, HT2) and of ADD (HT4), which 0.6.4 did not keep. An ADD that states
#     other properties is refused (HT6), and an edge written without a direction runs both ways (HT7).
#     An edge against its direction (HT3) and a write that follows the rules (HT5) are as in 0.6.4
case("HT1", "CREATE (s:Stop {name: 5}) RETURN s.name AS name", CYPHER, "altered_type")
case("HT2", "SHOW NODE TYPES", GQL, "altered_type")
case("HT3", "CREATE (:Halt)-[r:LEG]->(:Stop) RETURN type(r) AS type", CYPHER, "altered_type")
case("HT4", "CREATE (l:Line {number: 'one'}) RETURN l.number AS number", CYPHER, "altered_type")
case("HT5", "CREATE (s:Stop {name: 'Zuid'})-[r:LEG]->(:Halt) RETURN s.name AS name, type(r) AS type", CYPHER, "altered_type")
case("HT6", "ALTER CURRENT GRAPH TYPE ADD { (:Stop {name INT64}) }", CYPHER, "altered_type")
case("HT7", "CREATE (:Stop)-[r:NEAR]->(:Halt) RETURN type(r) AS type", CYPHER, "altered_type")

# HW: two spellings of one relationship type in a MATCH are one type (0.6.5; one relationship matched
#     both hops). HW4 is right, as GQL lets an edge repeat without DIFFERENT EDGES
case("HW1", "MATCH (a:Person)-[:KNOWS]->(b)<-[:knows]-(c) RETURN a.name AS a, b.name AS b, c.name AS c", CYPHER)
case("HW2", "MATCH (b:Person) RETURN b.name AS b, COUNT { MATCH (a)-[:KNOWS]->(b)<-[:knows]-(c) } AS c", CYPHER)
case("HW3", "MATCH DIFFERENT EDGES (a:Person)-[:KNOWS]->(b), (c)-[:knows]->(b) RETURN a.name AS a, b.name AS b, c.name AS c", GQL)
case("HW4", "MATCH (a:Person)-[:KNOWS]->(b)<-[:knows]-(c) RETURN a.name AS a, b.name AS b, c.name AS c", GQL)

# HX: a SPARQL FILTER over the join of a sub-SELECT, VALUES or a UNION reads the joined row, not one side of
#     the join (0.6.5; HX1 gave a row per person, HX2 and HX3 kept or lost rows by the order of the rows and
#     branches). HX4 is right
case("HX1", RDF_PREFIXES + "SELECT ?s WHERE { { SELECT ?s WHERE { ?s ex:age ?a } } FILTER(?a > 0) }", SPARQL, "rdf")
case("HX2", "SELECT ?z WHERE { VALUES ?z { 2 UNDEF } FILTER(?z > 1) VALUES ?z { UNDEF 2 } }", SPARQL, "rdf")
case("HX3", "SELECT ?y ?z WHERE { VALUES ?z { 2 UNDEF } FILTER(!BOUND(?z)) { BIND(1 AS ?y) } UNION { BIND(2 AS ?z) } }", SPARQL, "rdf")
case("HX4", "SELECT ?z WHERE { VALUES ?z { 1 2 } FILTER(?z > 1) VALUES ?z { 2 3 } }", SPARQL, "rdf")

# A sum or a difference of dates, datetimes and durations that does not fit (0.6.5; a wrong value
#     without an error), and a time that goes round the clock. HJ127 is right. HJ175: the longest
#     negative duration, which has no opposite, taken from a datetime
case("HJ124", "RETURN toString(localdatetime('2400-01-01T00:00') - localdatetime('2000-01-01T00:00')) AS d")
case("HJ125", "RETURN toString(localdatetime('2024-01-01T00:00') + duration({days: 200000000})) AS a")
case("HJ126", "RETURN toString(duration({hours: 2000000}) + duration({hours: 2000000})) AS d, toString(date('2024-01-01') + duration({years: 9000000})) AS a")
case("HJ127", "RETURN toString(localdatetime('2292-01-01T00:00') - localdatetime('2000-01-01T00:00')) AS d, toString(date('2400-01-01') - date('2000-01-01')) AS e")
case("HJ128", "RETURN toString(localtime('23:59') + duration({hours: 2562047})) AS a, toString(localtime('00:01') - duration({hours: 2562047})) AS b")
case("HJ175", "RETURN toString(localdatetime('1970-01-01T00:00:00') - duration({nanoseconds: -9223372036854775807 - 1})) AS a, toString(datetime('2024-01-01T00:00:00+02:00') - duration({nanoseconds: -9223372036854775807 - 1})) AS b")
case("HJ132", "RETURN CAST([1, null] AS LIST<INT64>) AS a, CAST(['2.5', ' 4 '] AS LIST<INT64>) AS b, CAST(['2024-03-15'] AS LIST<DATE>) AS c", GQL)
case("HJ133", "RETURN CAST([1, 'Alix'] AS LIST<INT64>) AS a", GQL)
case("HJ134", "RETURN CAST([1e300] AS LIST<INT64>) AS a", GQL)
case("HJ135", "RETURN datetime({year: 2024, timezone: 'Europe/Amsterdam'}) AS a")
case("HJ136", "RETURN toString(datetime({year: 2024, timezone: '+02:00'})) AS a, datetime({year: 2024, timezone: null}) AS b, time('12:00+19:00') AS c")
case("HJ137", "RETURN CAST([1] AS LIST<INT32>) AS a", GQL)
case("HJ138", "RETURN CAST([1] AS LIST<LIST>) AS a, CAST([{a: 1}] AS LIST<MAP>) AS b, CAST([] AS LIST<INT32>) AS c", GQL)

# HZ: a value that counts what its own clause writes reads the graph before the clause, for every row (0.6.5;
#     each row read what the rows before it wrote: HZ4 gave 0, 1, 2 per node, HZ5 was refused). In
#     order on the `writes` fixture; HZ7 is right: a clause reads what the one before it wrote
count_t = "COUNT { (a)-[:TALLIES]->() }"
case("HZ1", "INSERT (:Tally {k: 1}), (:Tally {k: 2})", GQL, "writes")
case("HZ2", "MATCH (a:Tally {k: 1}) FOR i IN [1, 2, 3] INSERT (a)-[:TALLIES {n: " + count_t + "}]->(:Slip)", GQL, "writes")
case("HZ3", "MATCH (a:Tally {k: 2}) UNWIND [1, 2, 3] AS i CREATE (a)-[:TALLIES {n: [x IN [1] | " + count_t + "][0]}]->(:Slip)", CYPHER, "writes")
case("HZ4", "MATCH (a:Tally)-[t:TALLIES]->() RETURN a.k AS k, t.n AS n", BOTH, "writes")
case("HZ5", "MATCH (a:Tally) SET a.c = COUNT { MATCH (d:Tallied) }, a:Tallied", CYPHER, "writes")
case("HZ6", "MATCH (a:Tally) RETURN a.k AS k, a.c AS c", BOTH, "writes")
case("HZ7", "MATCH (a:Tally {k: 1}) CREATE (a)-[:TALLIES {n: 9}]->(:Slip) SET a.c = " + count_t + " RETURN a.c AS c", CYPHER, "writes")

# A name that a WITH dropped, read in a later clause: by a subquery, and in a bare pattern. HJ152
# passes it on.
case("HJ150", "MATCH (p:Person), (q:Person {name: 'Gus'}) WITH p MATCH (p) WHERE NOT EXISTS { MATCH (p)-[:KNOWS]->(r) WHERE r.name = q.name } RETURN p.name AS n")
case("HJ151", "MATCH (p:Person), (q:Person {name: 'Gus'}) WITH p WITH p LIMIT 9 WHERE (p)-[:KNOWS]->(q) RETURN p.name AS n", CYPHER)
case("HJ152", "MATCH (p:Person), (q:Person {name: 'Gus'}) WITH p, q MATCH (p) WHERE NOT EXISTS { MATCH (p)-[:KNOWS]->(r) WHERE r.name = q.name } RETURN p.name AS n")
# The same in a sort key, and one that names what its own WITH drops
case("HJ153", "MATCH (p:Person), (q:Person {name: 'Gus'}) WITH p WITH p ORDER BY exists((p)-[:KNOWS]->(q)) DESC, p.name LIMIT 1 RETURN p.name AS n", CYPHER)
case("HJ154", "MATCH (p:Person), (q:Person {name: 'Gus'}) WITH p ORDER BY exists((p)-[:KNOWS]->(q)) DESC, p.name LIMIT 1 RETURN p.name AS n", CYPHER)

# The body of a list expression reads a column of a CALL without YIELD, as in 0.6.4; HJ157 and HJ158
# read a name that nothing gives
case("HJ155", "CALL grafeo.labels() MATCH (p:Person) WHERE any(i IN ['City'] WHERE label = i) RETURN p.name AS n")
ordered("HJ156", "CALL grafeo.labels() MATCH (p:Person {name: 'Alix'}) RETURN count(*) AS c, [i IN ['City'] | label = i] AS l ORDER BY c, l[0]")
case("HJ157", "CALL grafeo.labels() MATCH (p:Person) WHERE none(i IN ['City'] WHERE labl = i) RETURN p.name AS n")
case("HJ158", "CALL grafeo.labels() MATCH (p:Person) RETURN count([i IN ['City'] | labl = i][0]) AS c")

# The condition of an OPTIONAL MATCH behind a CALL without YIELD and another clause: the p in its
# subquery is the row's
case("HJ159", "CALL grafeo.labels() MATCH (p:Person) CALL grafeo.labels() OPTIONAL MATCH (m:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.name = m.name } RETURN DISTINCT p.name AS n, m.name AS m")
case("HJ160", "CALL grafeo.labels() MATCH (p:Person) MATCH s = shortestPath((p)-[:KNOWS*0..3]->(z:Person)) OPTIONAL MATCH (m:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.name = m.name } RETURN DISTINCT p.name AS n, m.name AS m")

# A WHERE after the ORDER BY or LIMIT of a WITH, or a second WHERE, whose subquery names what the
# WITH leaves out; for a FILTER (HJ165) it is a new variable
case("HJ161", "MATCH (p:Person) WITH p AS x LIMIT 99 WHERE EXISTS { MATCH (p)-[:KNOWS]->() } RETURN x.name AS n")
case("HJ162", "MATCH (p:Person) WITH DISTINCT p AS x ORDER BY x.name WHERE COUNT { MATCH (p)-[:KNOWS]->() } > 0 RETURN x.name AS n")
case("HJ163", "MATCH (p:Person) WITH p AS x WHERE p.age > 0 WHERE NOT EXISTS { MATCH (p)-[:KNOWS]->() } RETURN x.name AS n")
case("HJ164", "CALL grafeo.labels() MATCH (p:Person) WITH p AS x LIMIT 99 WHERE EXISTS { MATCH (p)-[:KNOWS]->() } RETURN DISTINCT x.name AS n")
case("HJ165", "MATCH (p:Person) WITH p AS x LIMIT 99 FILTER EXISTS { MATCH (p)-[:KNOWS]->() } RETURN x.name AS n", GQL)

# A subquery in one side of a union whose pattern uses a name of the other side: its own variable
case("HJ166", "MATCH (d WHERE EXISTS { MATCH (d)-[:KNOWS]->(a:Person) })-[:KNOWS]->(b) | (d)-[:LIVES_IN]->(a) RETURN d.name AS d, b.name AS b, a.name AS a", GQL)

# The pattern of a subquery that names a column of a CALL without YIELD (0.6.5; a new variable
# matched any node). HJ169 and HJ170 name the column apart
case("HJ167", "CALL grafeo.labels() MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(label) } RETURN DISTINCT p.name AS n")
case("HJ168", "MATCH (p:Person) CALL grafeo.labels() WITH DISTINCT p WHERE COUNT { MATCH (p)-[label:KNOWS]->() } > 0 RETURN p.name AS n")
case("HJ169", "CALL grafeo.labels() YIELD label AS l MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(label) } RETURN DISTINCT p.name AS n")
case("HJ170", "CALL grafeo.labels() MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) } RETURN DISTINCT p.name AS n")

# Two conditions on the edges of one path, one of which calls its edge as the row calls a node
# (0.6.5; the other one read the edge for the node). HJ178 names the edges apart
case("HJ176", "MATCH (f:Person) MATCH p = (f)-[:KNOWS*1..2]->(t) WHERE all(e IN edges(p) WHERE e.since > f.age) AND all(f IN edges(p) WHERE f.w > 0) RETURN f.name AS n, count(*) AS c ORDER BY n")
case("HJ177", "MATCH (f:Person) MATCH p = (f)-[:KNOWS*1..2]->(t) WHERE all(f IN edges(p) WHERE f.w > 0) AND all(e IN edges(p) WHERE f.age IS NULL) RETURN f.name AS n, count(*) AS c ORDER BY n")
case("HJ178", "MATCH (f:Person) MATCH p = (f)-[:KNOWS*1..2]->(t) WHERE all(e IN edges(p) WHERE e.since > f.age) AND all(g IN edges(p) WHERE g.w > 0) RETURN f.name AS n, count(*) AS c ORDER BY n")

# HY: a condition or a quantifier on an edge that a statement creates is refused (0.6.5; it was ignored, and
#     each of HY1 to HY4 made one edge, which HY5 counts). HY6 is right: an IN after an EXISTS, which the
#     optimizer moves below it
case("HY1", "CREATE (:HyNode)-[r:HY WHERE r.k = 1]->(:HyNode)", CYPHER, "writes")
case("HY2", "INSERT (:HyNode)-[:HY]->{2}(:HyNode)", GQL, "writes")
case("HY3", "INSERT (:HyNode)-[:HY]->?(:HyNode)", GQL, "writes")
case("HY4", "INSERT (:HyNode)-[:HY*2]->(:HyNode)", GQL, "writes")
case("HY5", "MATCH (:HyNode)-[r:HY]->() RETURN count(r) AS n", BOTH, "writes")
case("HY6", "MATCH (a:Person) FILTER EXISTS { MATCH (a)-[:KNOWS]->()-[:KNOWS]->() } FILTER a.name IN ['Alix', 1, null, 'Mia'] RETURN a.name AS a", GQL)

# IA: a value of a SET that reads another node or edge than those the clause writes, and a text_score, read the
#     graph before the clause, for every row (0.6.5; the values followed the order of the rows). In order on the
#     `writes` fixture, on nodes of their own for each language. IA5 and IA6 are right: a value adds up over the
#     rows through the variable the clause writes
for number, languages in (("1", GQL), ("2", CYPHER)):
    make = "INSERT" if languages == GQL else "CREATE"
    chain_a = f"MATCH (a:Link{number})-[r:LINKS]->(b:Link{number})"
    case(f"IA1{number}", f"{make} (e:Link{number} {{i: 3, k: 30}}), (d:Link{number} {{i: 2, k: 20}}), (c:Link{number} {{i: 1, k: 10}}), (c)-[:LINKS {{w: 1}}]->(d), (d)-[:LINKS {{w: 2}}]->(e)", languages, "writes")
    case(f"IA2{number}", f"{chain_a} SET a.k = b.k + 1", languages, "writes")
    case(f"IA3{number}", f"MATCH (a:Link{number}) RETURN a.i AS i, a.k AS k", languages, "writes")
    case(f"IA4{number}", f"{chain_a} SET a += {{c: b.k, k: CASE WHEN b.k > 0 THEN endNode(r).k ELSE 0 END}} RETURN a.i AS i", languages, "writes")
    each = "FOR x IN [1, 2]" if languages == GQL else "UNWIND [1, 2] AS x"
    case(f"IA5{number}", f"MATCH (a:Link{number}) {each} SET a.sum = coalesce(a.sum, 0) + x", languages, "writes")
    case(f"IA6{number}", f"MATCH (a:Link{number}) RETURN a.i AS i, a.k AS k, a.c AS c, a.sum AS s", languages, "writes")
    case(f"IA7{number}", f"{make} (:Note{number} {{body: 'lisbon'}}), (:Note{number} {{body: 'lisbon'}}), (:Note{number} {{body: 'lisbon'}})", languages, "writes")
    case(f"IA8{number}", f"CREATE INDEX note{number} FOR (n:Note{number}) ON (n.body) USING TEXT", GQL, "writes")
    case(f"IA9{number}", f"MATCH (n:Note{number}) SET n.score = text_score(n.body, 'lisbon'), n.body = 'porto'", languages, "writes")
    case(f"IA10{number}", f"MATCH (n:Note{number}) RETURN count(DISTINCT n.score) AS scores", languages, "writes")

# NV: numbers compare by value across kinds (#907). A whole float from 2^53 up takes its exact
#     value, so it is not equal to a decimal that only looks near it. On 0.6.5 Decimal::cmp_f64 read
#     the float by its shortest text (here 1152921504606847000) and compared that with the decimal,
#     so NV1 was true (the texts agree) and NV4's toDecimal gave that text, not 2^60. NV5 and NV6
#     are right on 0.6.5 (int neighbour, a tenth)
case("NV1", "RETURN 1.152921504606846976e18 = 1152921504606847000M AS eq", GQL, "empty")
case("NV2", "RETURN 1.152921504606846976e18 < 1152921504606847000M AS lt", GQL, "empty")
case("NV3", "RETURN 1152921504606847000M = 1.152921504606846976e18 AS eq", GQL, "empty")
case("NV4", "RETURN toDecimal(1.152921504606846976e18) = 1152921504606846976M AS eq", GQL, "empty")
case("NV5", "RETURN 1.152921504606846976e18 = 1152921504606846977 AS eq", GQL, "empty")
case("NV6", "RETURN 0.1e0 = 0.1 AS eq", GQL, "empty")

# KA: the abbreviated any-direction edge (a)-(b), a dash with no bracket, is the same as (a)-[]-(b)
#     (GQL 16.7); 0.6.5 had a syntax error. KA3 is the SQL/PGQ form inside GRAPH_TABLE
case("KA1", "MATCH (a:Person)-(b:Person) RETURN count(*) AS n", GQL)
case("KA2", "MATCH (a:Person)-(b) RETURN count(*) AS n", GQL)
case("KA3", "SELECT COUNT(*) AS n FROM GRAPH_TABLE (MATCH (a:Person)-(b:Person) COLUMNS (1 AS one))", SQL)

# PP: SET and REMOVE of a parenthesised property (n).name is the same as the bare form (#800);
#     0.6.5 rejected the parenthesis. On nodes of their own, in order on the writes fixture
case("PP1", "CREATE (:Par {name: 'old', keep: 42})", CYPHER, "writes")
case("PP2", "MATCH (n:Par) SET (n).name = 'new'", CYPHER, "writes")
case("PP3", "MATCH (n:Par) RETURN n.name AS name, n.keep AS keep", CYPHER, "writes")
case("PP4", "MATCH (n:Par) REMOVE (n).name", CYPHER, "writes")
case("PP5", "MATCH (n:Par) RETURN n.name AS name, n.keep AS keep", CYPHER, "writes")

# KB: the smallest hexadecimal and octal integer literals (#800); 0.6.5 had a syntax error at the
#     64-bit minimum
case("KB1", "RETURN -0x8000000000000000 AS n", CYPHER, "empty")
case("KB2", "RETURN -0o1000000000000000000000 AS n", CYPHER, "empty")

# KC: DETACH DELETE of an expression that yields a node, not only a bare variable (#797); 0.6.5
#     rejected it. On nodes of their own, in order on the writes fixture
case("KC1", "CREATE (:Del {k: 1}), (:Del {k: 2}), (:Del {k: 3})", CYPHER, "writes")
case("KC2", "MATCH (n:Del) WITH collect(n) AS ns DETACH DELETE ns[0]", CYPHER, "writes")
case("KC3", "MATCH (n:Del) RETURN count(n) AS c", CYPHER, "writes")

# KD: normalized betweenness is divided by (n-1)(n-2) (networkx directed), so 0.6.5's scores were
#     twice too high. KD2 is the control: the unnormalized scores do not change
ordered("KD1", "CALL grafeo.betweenness_centrality(true) YIELD node_id, centrality MATCH (p:Person) WHERE id(p) = node_id RETURN p.name AS n, centrality AS c ORDER BY n")
ordered("KD2", "CALL grafeo.betweenness_centrality(false) YIELD node_id, centrality MATCH (p:Person) WHERE id(p) = node_id RETURN p.name AS n, centrality AS c ORDER BY n")

# NT: a SPARQL path may start with `a` (rdf:type), and a blank-node bracket [] may stand
#     in a WHERE and in an OPTIONAL; 0.6.5 refused the leading `a` with a syntax error and
#     missed the OPTIONAL bracket row.
ordered("NT1", "PREFIX ex: <http://ex.org/> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> SELECT ?c WHERE { ex:rex a/rdfs:subClassOf* ?c } ORDER BY str(?c)", SPARQL, "rdf_classes")
ordered("NT2", "PREFIX : <urn:> SELECT ?o ?x WHERE { ?s :p [ :q ?o ] OPTIONAL { ?s :r [ :s ?x ] } } ORDER BY ?o", SPARQL, "rdf_blank")

# NW: blank-node brackets in SPARQL writes (corpus order on rdf_blank_writes). INSERT DATA with
#     two brackets makes two nodes (0.6.5 made one); a DELETE whose pattern has a bracket is
#     refused now (42001, use a variable), where 0.6.5 either deleted nothing for an object
#     bracket or every match for a subject bracket; the reads after show the data.
case("NW1", "PREFIX : <urn:> INSERT DATA { :a :p [ :name \"A\" ] . :b :p [ :name \"B\" ] }", SPARQL, "rdf_blank_writes")
ordered("NW2", "PREFIX : <urn:> SELECT ?n WHERE { ?s :p ?o . ?o :name ?n } ORDER BY ?n", SPARQL, "rdf_blank_writes")
case("NW3", "PREFIX : <urn:> INSERT DATA { :x :p [ :q 1 ] . :y :p [ :q 2 ] . :z :p [ :q 3 ] }", SPARQL, "rdf_blank_writes")
case("NW4", "PREFIX : <urn:> DELETE WHERE { ?s :p [] }", SPARQL, "rdf_blank_writes")
case("NW5", "PREFIX : <urn:> SELECT (count(*) AS ?c) WHERE { ?s :p ?o }", SPARQL, "rdf_blank_writes")
case("NW6", "PREFIX : <urn:> DELETE WHERE { [ ] :p ?o }", SPARQL, "rdf_blank_writes")
case("NW7", "PREFIX : <urn:> SELECT (count(*) AS ?c) WHERE { ?s :p ?o }", SPARQL, "rdf_blank_writes")
case("NW8", "PREFIX : <urn:> DELETE WHERE { ?s :p [ :q \"x\" ] }", SPARQL, "rdf_blank_writes")

# NX: Gremlin values('name','age') over several vertices yields each vertex's properties in turn,
#     and ORDER BY over a 2^60 float beside the decimal and an integer neighbour sorts by exact
#     value (#907); with the decimal first, as 0.6.5 sorts three of the six orders right.
ordered("NX1", "g.V().hasLabel('Person').order().by('name').values('name', 'age')", GREMLIN)
ordered("NX2", "UNWIND [1152921504606847000M, 1.152921504606846976e18, 1152921504606846977] AS x RETURN x ORDER BY x", GQL)

# fmt: on
