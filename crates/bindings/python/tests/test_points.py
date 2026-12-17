"""A point round-trips as a `grafeo.Point` (experimental, new in 0.6.4): it comes
back as one, and passed as a parameter it is the same engine value.
"""

import math
from decimal import Decimal

import grafeo
import pytest
from grafeo import GrafeoDB

AMSTERDAM = {"longitude": 4.9041, "latitude": 52.3676}
EACH_SYSTEM = [
    (AMSTERDAM, "wgs-84", 4326),
    ({**AMSTERDAM, "height": -2.0}, "wgs-84-3d", 4979),
    ({"x": 1.5, "y": -2.0}, "cartesian", 7203),
    ({"x": 1.5, "y": -2.0, "z": 0.0}, "cartesian-3d", 9157),
]


@pytest.fixture
def db():
    return GrafeoDB()


def value(db, expression, params=None):
    return db.execute(f"RETURN {expression} AS v", params or {})[0]["v"]


@pytest.mark.parametrize(("keywords", "crs", "srid"), EACH_SYSTEM)
def test_each_system_round_trips(db, keywords, crs, srid):
    point = grafeo.Point(**keywords)
    assert (point.crs, point.srid) == (crs, srid)

    back = value(db, "$p", {"p": point})
    assert type(back) is grafeo.Point
    assert back == point
    assert hash(back) == hash(point)
    assert {name: getattr(back, name) for name in keywords} == keywords

    # Stored, and read inside a list and a map.
    db.execute("INSERT (:Place {at: $p, all: [$p], more: {at: $p}})", {"p": point})
    row = db.execute("MATCH (n:Place) RETURN n.at AS at, n.all AS l, n.more AS m")[0]
    assert (row["at"], row["l"], row["m"]) == (point, [point], {"at": point})


@pytest.mark.parametrize(("keywords", "crs", "srid"), EACH_SYSTEM)
def test_the_crs_and_srid_may_be_named(keywords, crs, srid):
    point = grafeo.Point(**keywords)
    assert grafeo.Point(**keywords, crs=crs) == point
    assert grafeo.Point(**keywords, srid=srid) == point


@pytest.mark.parametrize("system", [{"crs": "wgs-84-3d"}, {"srid": 4979}])
def test_x_y_z_are_degrees_and_a_height_in_a_wgs84_system(system):
    point = grafeo.Point(**AMSTERDAM, height=-2)
    assert grafeo.Point(x=4.9041, y=52.3676, z=-2, **system) == point


@pytest.mark.parametrize(("keywords", "crs", "srid"), EACH_SYSTEM)
def test_the_repr_makes_the_same_point(keywords, crs, srid):
    point = grafeo.Point(**keywords)
    assert eval(repr(point)) == point


def test_the_texts():
    point = grafeo.Point(**AMSTERDAM)
    assert repr(point) == "grafeo.Point(longitude=4.9041, latitude=52.3676)"
    assert str(point) == "point({srid: 4326, x: 4.9041, y: 52.3676})"


def test_the_coordinates_by_either_name():
    point = grafeo.Point(**AMSTERDAM, height=3)
    assert (point.x, point.y, point.z) == (4.9041, 52.3676, 3.0)
    assert (point.longitude, point.latitude, point.height) == (4.9041, 52.3676, 3.0)
    flat = grafeo.Point(x=1, y=2)
    assert (flat.x, flat.y, flat.z) == (1.0, 2.0, None)
    assert (flat.longitude, flat.latitude, flat.height) == (None, None, None)


def test_equality_is_by_system_and_coordinates():
    assert grafeo.Point(x=0.0, y=1) == grafeo.Point(x=-0.0, y=1)
    assert hash(grafeo.Point(x=0.0, y=1)) == hash(grafeo.Point(x=-0.0, y=1))
    assert grafeo.Point(x=1, y=2) != grafeo.Point(longitude=1, latitude=2)
    assert grafeo.Point(x=1, y=2) != grafeo.Point(x=1, y=2, z=0)
    assert grafeo.Point(x=1, y=2) != {"x": 1.0, "y": 2.0}


def test_an_exact_number_is_taken_as_a_float():
    assert grafeo.Point(x=Decimal("0.1"), y=2) == grafeo.Point(x=0.1, y=2.0)


def test_a_point_cannot_be_changed():
    with pytest.raises(AttributeError):
        grafeo.Point(x=1, y=2).x = 3


@pytest.mark.parametrize(
    ("keywords", "named"),
    [
        ({}, "longitude"),
        ({"x": 1}, "`y`"),
        ({"x": 1, "y": None}, "`y`"),
        ({"x": 1, "latitude": 2}, "`latitude`"),
        ({"x": "1", "y": 2}, "`x`"),
        ({"x": True, "y": 2}, "`x`"),
        ({"x": math.nan, "y": 2}, "`x`"),
        ({"x": 1, "y": math.inf}, "`y`"),
        ({"longitude": 0, "latitude": 90.5}, "latitude 90.5"),
        ({"longitude": 180.5, "latitude": 0}, "longitude 180.5"),
        ({**AMSTERDAM, "crs": "cartesian"}, "crs gives cartesian"),
        ({"x": 1, "y": 2, "srid": 4979}, "`z`"),
        ({"x": 1, "y": 2, "z": 3, "srid": 4326}, "`z`"),
        ({"x": 180.5, "y": 2, "srid": 4326}, "longitude 180.5"),
        ({"x": 1, "y": 2, "crs": "cartesian", "srid": 4326}, "wgs-84"),
        ({"x": 1, "y": 2, "crs": "mercator"}, "mercator"),
        ({"x": 1, "y": 2, "srid": 3857}, "3857"),
    ],
)
def test_bad_coordinates_raise_value_error(keywords, named):
    with pytest.raises(ValueError, match=named):
        grafeo.Point(**keywords)


def test_coordinates_are_keywords_only():
    with pytest.raises(TypeError):
        grafeo.Point(4.9041, 52.3676)
    with pytest.raises(TypeError):
        grafeo.Point(longitude=4.9041, lat=52.3676)


def test_a_dict_with_the_keys_of_a_point_stays_a_map(db):
    for given in [{"x": 1.0, "y": 2.0}, {"crs": "wgs-84", **AMSTERDAM}]:
        assert value(db, "$p", {"p": given}) == given


def test_a_dataframe_holds_the_text(db):
    pytest.importorskip("pandas")
    db.execute("INSERT (:City {at: $p})", {"p": grafeo.Point(**AMSTERDAM)})
    frame = db.execute("MATCH (c:City) RETURN c.at AS at").to_pandas()
    assert list(frame["at"]) == ["point({srid: 4326, x: 4.9041, y: 52.3676})"]
