"""A Python list of floats is stored as it is; `grafeo.vector` makes a vector.

A list of only floats used to become a VECTOR of 32-bit floats: 19.99 came
back as 19.989999771118164, and `x IN $v` missed values. A vector is now asked
for, with `grafeo.vector` or by a vector index on the property
(test_vector_list_writes.py). A list of numbers and a vector are equal when
the list would be stored as that vector, so data written either way is found.
"""

import array
import shutil
from pathlib import Path

import pytest

try:
    import grafeo

    GRAFEO_AVAILABLE = True
except ImportError:
    GRAFEO_AVAILABLE = False

pytestmark = pytest.mark.skipif(not GRAFEO_AVAILABLE, reason="Grafeo Python bindings not installed")

# 19.99 and 0.1 have other digits in 32 bits; 5.25 has the same.
FLOATS = [19.99, 5.25, 0.1]
IN_32_BITS = list(array.array("f", FLOATS))


@pytest.fixture
def db():
    return grafeo.GrafeoDB()


def one(result):
    """The only value of a result of one row and one column."""
    [row] = list(result)
    [value] = row.values()
    return value


def is_list(db, value):
    return one(db.execute("RETURN $v IS TYPED LIST AS l", {"v": value}))


def test_the_two_widths_differ():
    assert IN_32_BITS != FLOATS


# --- What each Python value becomes ---


@pytest.mark.parametrize(
    "value",
    [FLOATS, tuple(FLOATS), array.array("d", FLOATS), [*FLOATS[:2], 0.1]],
    ids=["list", "tuple", "array of doubles", "built list"],
)
def test_floats_keep_their_digits(db, value):
    assert one(db.execute("RETURN $v AS v", {"v": value})) == FLOATS
    assert is_list(db, value) is True


def test_an_array_of_32_bit_floats_is_a_list_of_its_values(db):
    value = array.array("f", FLOATS)
    assert one(db.execute("RETURN $v AS v", {"v": value})) == IN_32_BITS
    assert is_list(db, value) is True


@pytest.mark.parametrize("width", ["float64", "float32", "float16"])
def test_a_numpy_array_is_a_list_of_its_values(db, width):
    np = pytest.importorskip("numpy")
    value = np.array(FLOATS, dtype=width)
    expected = [float(x) for x in value]
    assert one(db.execute("RETURN $v AS v", {"v": value})) == expected
    assert one(db.execute("RETURN $v AS v", {"v": list(value)})) == expected
    assert is_list(db, value) is True


def test_lists_inside_lists_and_dicts_keep_their_digits(db):
    value = {"rows": [FLOATS, FLOATS], "deep": {"row": FLOATS}}
    assert one(db.execute("RETURN $v AS v", {"v": value})) == value


@pytest.mark.parametrize("value", [[], [float("inf"), 1.5], [-0.0, 1e300], [None, 1.5], [1, 1.5]])
def test_other_lists_are_unchanged(db, value):
    assert repr(one(db.execute("RETURN $v AS v", {"v": value}))) == repr(value)


# --- grafeo.vector ---


def test_vector_is_a_list_that_is_stored_as_a_vector(db):
    vector = grafeo.vector(FLOATS)
    assert isinstance(vector, list)
    assert vector == IN_32_BITS
    assert is_list(db, vector) is False
    db.create_node(["Doc"], {"emb": vector})
    assert one(db.execute("MATCH (d:Doc) RETURN d.emb IS TYPED LIST AS l")) is False
    back = one(db.execute("MATCH (d:Doc) RETURN d.emb AS emb"))
    assert type(back) is list
    assert back == IN_32_BITS


def test_vector_inside_a_list_and_a_dict_is_a_vector(db):
    vector = grafeo.vector(FLOATS)
    query = "RETURN $v.emb IS TYPED LIST AS l"
    assert one(db.execute(query, {"v": {"emb": vector}})) is False
    assert one(db.execute("RETURN $v[0] IS TYPED LIST AS l", {"v": [vector]})) is False


def test_vector_takes_tuples_and_arrays(db):
    for value in (tuple(FLOATS), array.array("d", FLOATS), array.array("f", FLOATS), [1, 2.5]):
        vector = grafeo.vector(value)
        assert is_list(db, vector) is False
        assert vector == list(array.array("f", value))


@pytest.mark.parametrize("width", ["float64", "float32", "float16"])
def test_vector_takes_numpy_arrays(db, width):
    np = pytest.importorskip("numpy")
    vector = grafeo.vector(np.array(FLOATS, dtype=width))
    assert is_list(db, vector) is False
    assert vector == [float(x) for x in np.array(FLOATS, dtype=width).astype("float32")]


def test_a_copy_or_a_slice_of_a_vector_is_a_plain_list(db):
    vector = grafeo.vector(FLOATS)
    assert is_list(db, list(vector)) is True
    assert is_list(db, vector[:2]) is True


def test_a_vector_changed_to_hold_a_text_is_refused(db):
    vector = grafeo.vector(FLOATS)
    vector.append("Prague")
    with pytest.raises(ValueError, match="parameter 'v': a vector holds numbers"):
        db.execute("RETURN $v AS v", {"v": vector})


# --- Every way to write one ---


def write_create_node(db):
    db.create_node(["P"], {"p": FLOATS})


def write_set_node_property(db):
    db.set_node_property(db.create_node(["P"], {}).id, "p", FLOATS)


def write_insert(db):
    db.execute("INSERT (:P {p: $v})", {"v": FLOATS})


def write_set(db):
    db.execute("INSERT (:P)")
    db.execute("MATCH (n:P) SET n.p = $v", {"v": FLOATS})


def write_set_map(db):
    db.execute("INSERT (:P)")
    db.execute("MATCH (n:P) SET n += $m", {"m": {"p": FLOATS}})


def write_merge(db):
    db.execute("MERGE (:P {p: $v})", {"v": FLOATS})


def write_unwind(db):
    db.execute("UNWIND $rows AS row INSERT (:P {p: row.p})", {"rows": [{"p": FLOATS}]})


def write_transaction(db):
    with db.begin_transaction() as tx:
        tx.execute("INSERT (:P {p: $v})", {"v": FLOATS})
        tx.commit()


def write_batch(db):
    db.batch_create_nodes_with_props("P", [{"p": FLOATS}])


def write_upsert(db):
    db.upsert_nodes(["P"], [{"k": 1, "p": FLOATS}], key="k")


WRITES = [
    write_create_node,
    write_set_node_property,
    write_insert,
    write_set,
    write_set_map,
    write_merge,
    write_unwind,
    write_transaction,
    write_batch,
    write_upsert,
]


@pytest.mark.parametrize("write", WRITES, ids=lambda write: write.__name__)
def test_a_written_list_keeps_its_digits(db, write):
    write(db)
    assert one(db.execute("MATCH (n:P) RETURN n.p AS p")) == FLOATS
    assert one(db.execute("MATCH (n:P) RETURN n.p IS TYPED LIST AS l")) is True


def test_an_edge_property_keeps_its_digits(db):
    alix, gus = (db.create_node(["Person"], {"name": name}) for name in ("Alix", "Gus"))
    edge = db.create_edge(alix.id, gus.id, "KNOWS", {"p": FLOATS})
    assert db.get_edge(edge.id).properties()["p"] == FLOATS
    db.set_edge_property(edge.id, "p", FLOATS[::-1])
    assert db.get_edge(edge.id).properties()["p"] == FLOATS[::-1]


def test_a_dataframe_column_of_lists_keeps_its_digits(db):
    pd = pytest.importorskip("pandas")
    db.import_df(pd.DataFrame({"k": [1], "p": [FLOATS]}), mode="nodes", label="P")
    assert one(db.execute("MATCH (n:P) RETURN n.p AS p")) == FLOATS


@pytest.mark.requires("cypher")
def test_cypher_keeps_the_digits(db):
    db.execute_cypher("CREATE (:P {p: $v})", {"v": FLOATS})
    assert one(db.execute_cypher("MATCH (n:P) RETURN n.p AS p")) == FLOATS


def test_batch_create_nodes_stores_vectors(db):
    db.batch_create_nodes("P", "p", [FLOATS])
    assert one(db.execute("MATCH (n:P) RETURN n.p IS TYPED LIST AS l")) is False


def test_a_reopened_file_gives_the_same_values(tmp_path):
    path = str(tmp_path / "floats.grafeo")
    db = grafeo.GrafeoDB(path)
    db.create_node(["P"], {"name": "list", "p": FLOATS})
    db.create_node(["P"], {"name": "vector", "p": grafeo.vector(FLOATS)})
    db.close()
    db = grafeo.GrafeoDB(path)
    query = "MATCH (n:P) RETURN n.name AS name, n.p AS p, n.p IS TYPED LIST AS l ORDER BY name"
    rows = [tuple(row.values()) for row in db.execute(query)]
    db.close()
    assert rows == [("list", FLOATS, True), ("vector", IN_32_BITS, False)]


# --- Lists as lists ---


def test_in_finds_the_numbers_of_the_list(db):
    db.execute("INSERT (:City {name: 'Prague', x: 10, y: 19.99}), (:City {name: 'Paris', x: 40})")
    for value, prop in (([10.0, 11.0], "x"), (FLOATS, "y")):
        query = f"MATCH (c:City) WHERE c.{prop} IN $v RETURN c.name AS name"
        assert one(db.execute(query, {"v": value})) == "Prague"


def test_an_item_and_the_size_of_the_list(db):
    assert one(db.execute("RETURN $v[0] AS x", {"v": FLOATS})) == 19.99
    assert one(db.execute("RETURN size($v) AS n", {"v": FLOATS})) == 3


# --- A list against a stored vector ---


@pytest.fixture(params=["list", "vector"])
def stored(request, db):
    """One :Doc whose `emb` is a list, or the vector 0.6.4 and older stored."""
    emb = FLOATS if request.param == "list" else grafeo.vector(FLOATS)
    db.create_node(["Doc"], {"name": "Alix", "emb": emb})
    return db


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (d:Doc) WHERE d.emb = $v RETURN d.name AS name",
        "MATCH (d:Doc {emb: $v}) RETURN d.name AS name",
        "MATCH (d:Doc) WHERE d.emb IN [$v] RETURN d.name AS name",
        "MATCH (d:Doc) WHERE NOT d.emb <> $v RETURN d.name AS name",
    ],
)
def test_the_list_finds_the_value_stored_either_way(stored, query):
    for value in (FLOATS, grafeo.vector(FLOATS)):
        assert one(stored.execute(query, {"v": value})) == "Alix"
    assert list(stored.execute(query, {"v": [19.99, 5.25, 0.2]})) == []
    assert list(stored.execute(query, {"v": FLOATS[:2]})) == []


@pytest.mark.parametrize("indexed", [False, True], ids=["no index", "property index"])
def test_merge_with_the_list_finds_the_value_stored_either_way(stored, indexed):
    if indexed:
        stored.create_property_index("emb")
    for value in (FLOATS, grafeo.vector(FLOATS), FLOATS):
        stored.execute("MERGE (:Doc {emb: $v})", {"v": value})
    assert one(stored.execute("MATCH (d:Doc) RETURN count(d) AS n")) == 1
    stored.execute("MERGE (:Doc {emb: $v})", {"v": [19.99, 5.25]})
    assert one(stored.execute("MATCH (d:Doc) RETURN count(d) AS n")) == 2


@pytest.mark.parametrize("indexed", [False, True], ids=["no index", "property index"])
def test_a_direct_lookup_with_the_list_finds_the_vector(db, indexed):
    node = db.create_node(["Doc"], {"emb": grafeo.vector(FLOATS)})
    if indexed:
        db.create_property_index("emb")
    assert db.find_nodes_by_property("emb", FLOATS) == [node.id]
    assert db.find_nodes_by_property("emb", FLOATS[:2]) == []


@pytest.mark.parametrize(
    "function", ["cosine_similarity", "euclidean_distance", "dot_product", "manhattan_distance"]
)
def test_a_distance_is_the_same_for_a_list_and_a_vector(stored, function):
    query = f"MATCH (d:Doc) RETURN {function}(d.emb, $v) AS s"
    as_list = one(stored.execute(query, {"v": [0.3, 0.1, 0.7]}))
    as_vector = one(stored.execute(query, {"v": grafeo.vector([0.3, 0.1, 0.7])}))
    assert as_list is not None
    assert as_list == as_vector


# --- A file 0.6.4 wrote ---

# tests/fixtures/released/write_float_lists.py of grafeo-engine wrote it with
# the released wheel, whose lists of floats are vectors in it. Its nodes by
# id: :Doc Alix, :Reading Gus, :Event Mia, :Event Jules, :Item Django. It holds
# a vector index, so only a build with that feature opens it.
RELEASED = (
    Path(__file__).resolve().parents[5]
    / "grafeo-engine/tests/fixtures/released/0.6.4/float-lists.grafeo"
)
ALIX, GUS, _MIA, JULES, DJANGO = range(5)


@pytest.fixture(
    params=[
        pytest.param(False, id="no index", marks=pytest.mark.requires("vector-index")),
        pytest.param(True, id="property index", marks=pytest.mark.requires("vector-index")),
    ]
)
def released(request, tmp_path):
    if not RELEASED.exists():
        pytest.skip(f"{RELEASED} is in the repository only")
    path = tmp_path / RELEASED.name
    shutil.copy(RELEASED, path)
    db = grafeo.GrafeoDB(str(path))
    if request.param:
        for name in ("emb", "row", "tag", "meta", "at"):
            db.create_property_index(name)
    yield db
    db.close()


@pytest.mark.parametrize(
    ("name", "value", "found"),
    [
        ("emb", FLOATS, [ALIX]),
        ("emb", FLOATS[:2], []),
        ("row", [19.99, 5.25], [GUS]),
        ("meta", {"row": [0.1, 0.2], "counts": [1, 2]}, [ALIX]),
        ("meta", {"row": [0.1, 0.3], "counts": [1, 2]}, []),
        ("at", [1766500000001, 7], [JULES]),
        ("at", [1766500000599, 7], []),
    ],
)
def test_a_lookup_in_a_released_file_finds_what_was_written(released, name, value, found):
    assert released.find_nodes_by_property(name, value) == found


def test_a_unique_list_of_a_released_file_is_not_written_twice(released):
    row = [19.99, 5.25]
    with pytest.raises(grafeo.GrafeoError, match="UNIQUE constraint"):
        released.create_node(["Reading"], {"name": "Harm", "row": row})
    with pytest.raises(grafeo.GrafeoError, match="UNIQUE constraint"):
        released.execute("INSERT (:Reading {name: 'Harm', row: $v})", {"v": row})
    released.execute("MERGE (:Reading {row: $v})", {"v": row})
    assert one(released.execute("MATCH (r:Reading) RETURN count(r) AS n")) == 1


@pytest.mark.parametrize(
    ("tag", "finds"),
    [
        ([0.1, 0.2], True),
        ([0.1, 0.3], False),
        ({"$in": [[0.1, 0.2]]}, True),
        ({"$nin": [[0.1, 0.2]]}, False),
        ({"$ne": [0.1, 0.2]}, False),
        ({"$ne": [0.1, 0.3]}, True),
    ],
)
def test_a_search_filter_finds_the_list_in_a_released_file(released, tag, finds):
    expected = [DJANGO] if finds else []
    found = released.vector_search("Item", "emb", [1.0, 0.5], k=1, filters={"tag": tag})
    assert [node for node, _ in found] == expected
    [found] = released.batch_vector_search("Item", "emb", [[1.0, 0.5]], k=1, filters={"tag": tag})
    assert [node for node, _ in found] == expected


@pytest.mark.parametrize("order", ["ASC", "DESC"])
def test_a_released_file_with_new_lists_goes_to_arrow(released, order):
    pa = pytest.importorskip("pyarrow")
    query = f"MATCH (d:Doc) RETURN d.emb AS emb ORDER BY d.name {order}"
    small = pa.list_(pa.field("item", pa.float32(), nullable=False), 3)
    assert released.execute(query).to_arrow().schema.field("emb").type == small
    released.create_node(["Doc"], {"name": "Harm", "emb": FLOATS})
    column = released.execute(query).to_arrow()["emb"]
    assert column.type == pa.list_(pa.float64())
    rows = [IN_32_BITS, FLOATS]
    assert column.to_pylist() == (rows if order == "ASC" else rows[::-1])
