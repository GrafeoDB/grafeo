"""The memory settings from Python (#751): `GrafeoDB(memory_limit=..., query_memory_limit=...)`,
read back through `memory_usage()`. The default limit is enforced; a write past the limit raises
GRAFEO-S001 naming the memory limit and changes nothing; the query limit defaults to the global
one and never exceeds it.
"""

import warnings

import pytest

grafeo = pytest.importorskip("grafeo")

MIB = 1024 * 1024


def fill(db):
    """Writes 1 MiB statements until one is refused; returns the refusal."""
    for _ in range(10_000):
        try:
            db.execute("UNWIND range(1, 1024) AS i INSERT (:Fill {text: '" + "x" * 1000 + "'})")
        except grafeo.GrafeoError as error:
            return error
    pytest.fail("the limit never bound")


def count(db, label):
    return list(db.execute(f"MATCH (n:{label}) RETURN count(n) AS c"))[0]["c"]


def test_the_settings_read_back():
    db = grafeo.GrafeoDB(memory_limit=64 * MIB, query_memory_limit=8 * MIB)
    usage = db.memory_usage()
    assert usage["limit_bytes"] == 64 * MIB
    assert usage["query_limit_bytes"] == 8 * MIB


def test_the_report_has_every_part_and_its_fields():
    """The dict is the engine's whole report, the parts that hold nothing included."""
    usage = grafeo.GrafeoDB().memory_usage()
    parts = {
        "store": {
            "total_bytes",
            "clean_bytes",
            "pinned_bytes",
            "reclaimable_rows",
            "reclaimable_bytes",
        },
        "indexes": {"total_bytes", "vector_indexes", "text_indexes"},
        "mvcc": {"total_bytes", "average_chain_depth"},
        "caches": {"total_bytes", "plan_cache_limit_bytes"},
        "string_pool": {"total_bytes", "label_count"},
        "buffer_manager": {"budget_bytes", "hard_limit_bytes"},
        "rdf": {"total_bytes", "snapshot_bytes"},
        "cdc": {"total_bytes", "event_count", "limit_bytes"},
        "spill": {"total_bytes", "limit_bytes"},
    }
    limits = {"total_bytes", "limit_bytes", "query_limit_bytes", "reclaim_limit_bytes"}
    assert usage.keys() == limits | parts.keys()
    for part, fields in parts.items():
        assert fields <= usage[part].keys(), part
    assert isinstance(usage["mvcc"]["average_chain_depth"], float)
    assert 0 < usage["reclaim_limit_bytes"] <= usage["limit_bytes"]


def test_deleted_rows_wait_in_the_report():
    db = grafeo.GrafeoDB()
    db.execute("UNWIND range(1, 100) AS i INSERT (:Dev {id: i})")
    db.execute("MATCH (d:Dev) WHERE d.id > 50 DELETE d")
    assert db.memory_usage()["store"]["reclaimable_rows"] == 50
    db.gc()
    assert db.memory_usage()["store"]["reclaimable_rows"] == 0


def test_the_defaults():
    usage = grafeo.GrafeoDB().memory_usage()
    assert usage["limit_bytes"] > 0, "the default is enforced, so it is a number"
    assert usage["query_limit_bytes"] == usage["limit_bytes"]


def test_the_query_limit_never_exceeds_the_global_one():
    usage = grafeo.GrafeoDB(memory_limit=32 * MIB, query_memory_limit=256 * MIB).memory_usage()
    assert usage["query_limit_bytes"] == 32 * MIB


def test_a_write_past_the_limit_raises_and_changes_nothing():
    db = grafeo.GrafeoDB(memory_limit=64 * MIB)
    error = fill(db)
    assert error.error_code == "GRAFEO-S001", str(error)
    assert "memory limit" in str(error), str(error)
    held = count(db, "Fill")
    assert held > 0, "writes up to the limit succeeded"
    with pytest.raises(grafeo.GrafeoError):
        db.execute("UNWIND range(1, 1024) AS i INSERT (:Fill {text: '" + "x" * 1000 + "'})")
    assert count(db, "Fill") == held, "the refused write changed nothing"
    assert count(db, "Fill") > 0, "reads work at the limit"


@pytest.mark.parametrize("keywords", [{"memory_limit": -1}, {"query_memory_limit": -1}])
def test_a_negative_limit_is_refused(keywords):
    with pytest.raises((ValueError, OverflowError, grafeo.GrafeoError)):
        grafeo.GrafeoDB(**keywords)


def test_the_spill_settings_read_back(tmp_path):
    """A database file has a spill directory, so its spill settings read back."""
    db = grafeo.GrafeoDB(str(tmp_path / "zero.grafeo"), spill_limit=0)
    assert db.memory_usage()["spill"]["limit_bytes"] == 0, "zero: nothing spills"
    db.close()
    db = grafeo.GrafeoDB(
        str(tmp_path / "unlimited.grafeo"), spill_limit=16 * MIB, unlimited_spill=True
    )
    assert db.memory_usage()["spill"]["limit_bytes"] is None, "unlimited"
    db.close()


def test_an_in_memory_database_spills_nothing_whatever_the_settings():
    usage = grafeo.GrafeoDB(unlimited_spill=True).memory_usage()
    assert usage["spill"]["limit_bytes"] == 0


# Distinct 1 KiB strings: 20 MB of data, far past a 1 MiB limit once read.
FILLER = (
    "UNWIND range(1, 20000) AS i INSERT (:Fill {i: i, text: CAST(i AS STRING) || '"
    + "x" * 1000
    + "'})"
)


def test_an_open_of_a_file_past_the_limit_leaves_it_on_file_and_reads(tmp_path):
    """The open leaves the data in the file, so it holds less than the limit and does not
    warn (MEMORY_LIMIT_PASSED comes from an open that replays a log past the limit); every
    row reads."""
    path = str(tmp_path / "over.grafeo")
    db = grafeo.GrafeoDB(path)
    db.execute(FILLER)
    db.close()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tight = grafeo.GrafeoDB(path, memory_limit=MIB)
    assert not [w for w in caught if "MEMORY_LIMIT_PASSED" in str(w.message)]
    assert count(tight, "Fill") == 20000, "reads work past the limit"
    tight.close()


def test_an_open_that_holds_more_than_the_limit_warns_and_reads(tmp_path):
    """What an open keeps resident counts in grants of 4 KiB at least, so a 1 KiB limit is
    passed at the open: it warns with MEMORY_LIMIT_PASSED, and reads."""
    path = str(tmp_path / "small.grafeo")
    db = grafeo.GrafeoDB(path)
    db.execute("UNWIND range(1, 100) AS i INSERT (:Fill {i: i})")
    db.close()

    with pytest.warns(UserWarning, match="MEMORY_LIMIT_PASSED"):
        tiny = grafeo.GrafeoDB(path, memory_limit=1024)
    assert count(tiny, "Fill") == 100, "reads work past the limit"
    tiny.close()


def test_the_plan_cache_limit_reads_back():
    """#674: `plan_cache_limit` reads back as the report's `caches.plan_cache_limit_bytes`;
    it is capped at the memory limit, and 0 turns the cache off."""

    def caches(db):
        return db.memory_usage()["caches"]

    db = grafeo.GrafeoDB(memory_limit=64 * MIB, plan_cache_limit=8 * MIB)
    assert caches(db)["plan_cache_limit_bytes"] == 8 * MIB
    capped = grafeo.GrafeoDB(memory_limit=32 * MIB, plan_cache_limit=1024 * MIB)
    assert caches(capped)["plan_cache_limit_bytes"] == 32 * MIB
    assert caches(grafeo.GrafeoDB())["plan_cache_limit_bytes"] > 0, "the default is a share"
    off = grafeo.GrafeoDB(plan_cache_limit=0)
    for _ in range(2):
        off.execute("RETURN 1 AS one")
    assert caches(off)["plan_cache_limit_bytes"] == 0
    assert caches(off)["cached_plan_count"] == 0
    with pytest.raises((OverflowError, ValueError, TypeError)):
        grafeo.GrafeoDB(plan_cache_limit=-1)


@pytest.mark.requires("cdc")
def test_the_cdc_memory_limit_reads_back():
    """#679: `cdc_memory_limit` bounds the change log's bytes. It reads back as the report's
    `cdc.limit_bytes`, defaults to a sixteenth of the memory limit, is capped at the memory
    limit, and 0 is refused."""

    def cdc(db):
        return db.memory_usage()["cdc"]

    db = grafeo.GrafeoDB(memory_limit=64 * MIB, cdc_memory_limit=512 * 1024)
    assert cdc(db)["limit_bytes"] == 512 * 1024
    assert cdc(grafeo.GrafeoDB(memory_limit=64 * MIB))["limit_bytes"] == 4 * MIB, "a sixteenth"
    capped = grafeo.GrafeoDB(memory_limit=32 * MIB, cdc_memory_limit=1024 * MIB)
    assert cdc(capped)["limit_bytes"] == 32 * MIB
    with pytest.raises((ValueError, grafeo.GrafeoError)):
        grafeo.GrafeoDB(cdc_memory_limit=0)
