"""A call that waits for the database lock lets the other Python threads go on.

``compact()`` works on the database alone: it waits until the calls in progress are done, and
a call that comes after it waits for it. A call in progress can need the GIL to finish, as
these run Python code while they hold the lock. A waiting call that kept the GIL would then
stop all three for good.
"""

import subprocess
import sys

import pytest

# A hang ends here: the child prints what each thread was doing, and exits with an error. On a
# slow machine the calls can come in another order: the test then misses a hang, but still passes.
SECONDS = 60

CHILD = """
import datetime, faulthandler, json, sys, threading, time
from grafeo import GrafeoDB

faulthandler.dump_traceback_later(int(sys.argv[2]), exit=True)
db = GrafeoDB()
paris = db.create_node(["City"], {"name": "Paris"}).id
in_python = threading.Event()


def meet():
    "Python code of a call that holds the lock: lets the other two calls reach it."
    in_python.set()
    time.sleep(1)


class Zone(datetime.tzinfo):
    def utcoffset(self, at):
        meet()
        return datetime.timedelta(hours=1)


def meeting(function):
    def call(*args, **kwargs):
        meet()
        return function(*args, **kwargs)

    return call


def memory_usage():
    json.loads = meeting(json.loads)
    assert db.memory_usage()


def nodes_df():
    import pandas

    sys.modules["pyarrow"] = None
    pandas.DataFrame = meeting(pandas.DataFrame)
    assert len(db.nodes_df()) == 1


def create_node():
    at = datetime.datetime(2027, 1, 1, tzinfo=Zone())
    assert db.create_node(["Visit"], {"at": at})


def compact():
    in_python.wait()
    db.compact()


def get_node():
    in_python.wait()
    time.sleep(0.5)  # while compact() waits
    assert db.get_node(paris).properties()["name"] == "Paris"


def run(call):
    call()
    done.append(call.__name__)


done = []
calls = [globals()[sys.argv[1]], compact, get_node]
threads = [threading.Thread(target=run, args=(call,)) for call in calls]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert in_python.is_set()
assert len(done) == 3, done
"""


@pytest.mark.parametrize("call", ["memory_usage", "nodes_df", "create_node"])
def test_a_call_that_runs_python_code_ends_beside_compact_and_a_direct_call(call):
    if call == "nodes_df":
        pytest.importorskip("pandas")
    child = subprocess.run(
        [sys.executable, "-c", CHILD, call, str(SECONDS)], capture_output=True, text=True
    )
    assert child.returncode == 0, child.stderr
