"""A Ray task or actor reports what its whole process spent, once."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import types

import pytest

from _fake_ray import install_fake_ray
from batcher.dist.executors.ray_runtime import execute_metered, record_worker_metrics
from batcher.dist.executors.ray_runtime.task_cost import (
    MeasuredTask,
    ProcessCost,
    TaskCosts,
    _measured,
    billed,
    collect_actor_costs,
    task_costs,
)

pytestmark = pytest.mark.unit


class _Ray:
    """`ray.remote` for a two-value task: calling it runs it and returns a thunk per value."""

    def remote(self, **options):
        assert options["num_returns"] == 2

        def wrap(fn):
            def submit(*args):
                try:
                    values = fn(*args)
                except ValueError as exc:
                    return [_raiser(exc), _raiser(exc)]
                return [lambda: values[0], lambda: values[1]]

            task = types.SimpleNamespace(remote=submit)
            task.options = lambda **_: task
            return task

        return wrap


def _raiser(exc):
    def raise_it():
        raise exc

    return raise_it


@pytest.fixture
def ready(monkeypatch):
    install_fake_ray(monkeypatch)
    import ray

    monkeypatch.setattr(ray, "wait", lambda refs, num_returns=1, timeout=None: (refs, []))


def _burn() -> int:
    return sum(i * i for i in range(300_000))


def _cpu(documents) -> int:
    return sum(d["query"]["cpu_ns"] for d in documents)


def test_every_task_of_a_query_reports_and_its_result_is_unchanged(ready):
    task = MeasuredTask(_burn, _Ray(), {})
    out: list[dict] = []
    with task_costs(out):
        refs = [task.remote(), task.options(num_cpus=2).remote()]
    assert [ref() for ref in refs] == [_burn()] * 2
    assert len(out) == 2
    assert all(d["ops"] == [] and d["query"]["cpu_ns"] > 1_000_000 for d in out)


def test_a_failed_task_costs_only_its_own_report(ready):
    def fails():
        raise ValueError("no")

    out: list[dict] = []
    with task_costs(out):
        bad, good = (MeasuredTask(fn, _Ray(), {}).remote() for fn in (fails, _burn))
    assert good() == _burn()
    assert len(out) == 1
    with pytest.raises(ValueError, match="no"):
        bad()


def test_nothing_is_kept_outside_a_query_and_a_nested_stage_reports_to_its_own(ready):
    task = MeasuredTask(_burn, _Ray(), {})
    assert task.remote()() == _burn()
    outer: list[dict] = []
    inner: list[dict] = []
    with task_costs(outer):
        task.remote()
        with task_costs(inner):
            task.remote()
        with task_costs(None):  # a stage called without a list still belongs to the query
            task.remote()
    assert (len(outer), len(inner)) == (2, 1)


def test_a_stage_keeps_its_own_tasks_costs_with_the_cores_it_planned(ready):
    """Whether or not the query is profiled, and without taking them from it."""
    task = MeasuredTask(_burn, _Ray(), {})
    costs = TaskCosts()
    query: list[dict] = []
    assert costs.submit(task.remote, 2.0)() == _burn()
    with task_costs(query):
        task.remote()
        costs.submit(task.remote, 4.0)
    assert [cores for _, cores in costs.finished()] == [2.0, 4.0]
    assert all(document["query"]["cpu_ns"] > 1_000_000 for document, _ in costs.finished())
    assert len(query) == 2


def test_a_task_says_what_could_make_its_cpu_misleading(ready):
    costs = TaskCosts()
    costs.submit(MeasuredTask(_burn, _Ray(), {}).remote, 1.0)
    [(document, _)] = costs.finished()
    assert set(document["task"]) == {
        "invol_ctx_switches",
        "major_faults",
        "cpu_throttled_ratio",
        "cpu_thermal_events",
        "child_processes",
    }
    assert document["task"]["child_processes"] is False


def _aggregate_subplan() -> str:
    import pyarrow as pa

    from batcher.config import active_config

    batches = pa.table({"k": [i % 7 for i in range(200_000)]}).to_batches()
    key = {"alias": "k", "expr": {"e": "col", "name": "k"}}
    plan = {
        "op": "aggregate",
        "input": {"op": "scan", "source_id": 0},
        "group_keys": [key],
        "aggregates": [{"alias": "n", "func": "count_star"}],
    }
    return execute_metered(json.dumps(plan), [batches], active_config().engine_config_json())[1]


def test_a_document_made_inside_a_task_does_not_count_its_cpu_again():
    document, cost = _measured(_aggregate_subplan)()
    made = json.loads(document)
    assert made["query"]["cpu_ns"] > 0, "the learning loop still reads the sub-plan's own CPU"
    out = [json.loads(cost)]
    record_worker_metrics(None, [document], out)
    assert len(out) == 2
    assert out[1]["ops"] == made["ops"]
    assert _cpu(out) == json.loads(cost)["query"]["cpu_ns"] >= made["query"]["cpu_ns"]


def test_a_document_made_outside_a_task_keeps_its_cpu():
    """The control: a Flight worker's documents, and an actor's, have no task to report them."""
    document = _aggregate_subplan()
    out: list[dict] = []
    record_worker_metrics(None, [document], out)
    assert _cpu(out) == json.loads(document)["query"]["cpu_ns"] > 0


def test_an_actor_reports_what_it_spent_once_and_no_idle_time():
    cost = ProcessCost()

    class Actor:
        _cost = cost

        @billed
        def work(self):
            _spend(0.05)
            return "done"

    started = time.monotonic_ns()
    assert Actor().work() == "done"
    working = time.monotonic_ns() - started
    time.sleep(0.05)
    first = json.loads(cost.take())["query"]
    assert first["cpu_ns"] >= 0.05e9
    assert first["wall_ns"] <= working, "the time the actor sat idle was billed"
    second = json.loads(cost.take())["query"]
    assert second["wall_ns"] == 0
    assert second["cpu_ns"] < first["cpu_ns"] / 2, "the first run was billed twice"


def test_a_query_nobody_measures_does_not_leave_its_cost_for_the_next():
    asked = []

    class Actor:
        class process_cost:  # an actor method handle
            @staticmethod
            def remote():
                asked.append(1)

    collect_actor_costs([Actor()])
    assert asked == [1]
    collect_actor_costs([Actor()], retiring=True)  # about to be killed: no next query
    assert asked == [1]


def test_a_lost_actor_adds_nothing_and_costs_no_error(monkeypatch):
    from batcher.dist.executors import map as map_executor

    class Lost:
        def __getattr__(self, name):
            raise RuntimeError("actor died")

    collected: list[dict] = []
    with task_costs(collected):
        collect_actor_costs([Lost()])
    assert collected == []

    class LostOnCall:
        class _Method:
            def remote(self):
                raise RuntimeError("actor died")

        gpu_stats = gpu_vram_stats = _Method()

    pytest.importorskip("ray")
    assert map_executor._drain_gpu_stat(LostOnCall()) is None
    assert map_executor._drain_gpu_vram(LostOnCall()) is None


def _spend(seconds: float) -> None:
    end = time.process_time() + seconds
    while time.process_time() < end:
        pass


def test_an_actor_does_not_bill_its_next_query_for_the_time_it_sat_idle():
    cost = ProcessCost()
    with cost.call():
        _spend(0.02)
    cost.take()
    _spend(0.2)  # a warm actor's own threads, with no query on it
    with cost.call():
        _spend(0.02)
    _spend(0.05)  # between two calls of one query, where a UDF's threads can still be working
    with cost.call():
        pass
    spent = json.loads(cost.take())["query"]["cpu_ns"] / 1e9
    assert 0.07 <= spent < 0.15
    assert json.loads(cost.take())["query"] == {"cpu_ns": 0, "wall_ns": 0}


def test_the_module_imports_and_measures_without_the_unix_resource_module():
    """Windows has no `resource`, and every distributed query imports this module."""
    code = (
        "import sys; sys.modules['resource'] = None\n"
        "from batcher.dist.executors.ray_runtime import task_cost as t\n"
        "_, cost = t._measured(lambda: 1)()\n"
        "import json; assert json.loads(cost)['task']['major_faults'] == 0\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


_SPIN = "import time; e = time.process_time() + 0.3\nwhile time.process_time() < e: pass"

#: Spins for a line of input, then answers, and then waits for the next one.
_SPIN_WHEN_ASKED = """
import sys, time
for _ in sys.stdin:
    end = time.process_time() + 0.3
    while time.process_time() < end:
        pass
    print(flush=True)
"""


def test_a_program_the_task_runs_is_part_of_what_it_cost():
    """A UDF that shells out to ffmpeg read as idle, and was reserved a quarter of its cores."""

    def shells_out():
        subprocess.run([sys.executable, "-c", _SPIN], check=True)

    _, cost = _measured(shells_out)()
    document = json.loads(cost)
    assert document["query"]["cpu_ns"] >= 0.3e9
    assert document["task"]["child_processes"] is False


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux lists a process's children")
def test_a_child_still_running_counts_and_one_that_sits_idle_does_not():
    """The pool a process-pool UDF leaves behind stopped every later UDF from teaching."""
    child = subprocess.Popen(
        [sys.executable, "-c", _SPIN_WHEN_ASKED],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def asks_the_child():
        child.stdin.write("go\n")
        child.stdin.flush()
        child.stdout.readline()

    try:
        _, busy = _measured(asks_the_child)()
        _, idle = _measured(lambda: time.sleep(0.05))()
    finally:
        child.communicate()
    assert json.loads(busy)["query"]["cpu_ns"] >= 0.25e9
    assert json.loads(idle)["query"]["cpu_ns"] < 0.1e9


def test_a_child_that_ends_in_the_task_costs_only_what_it_used_there(monkeypatch):
    """It moves from the running children to the ended ones, bringing its whole past along."""
    from batcher.dist.executors.ray_runtime import task_cost

    ended = types.SimpleNamespace(children_user=0.0, children_system=0.0)
    running = [5_000_000_000]
    monkeypatch.setattr(task_cost.os, "times", lambda: ended)
    monkeypatch.setattr(task_cost.time, "process_time_ns", lambda: 0)
    monkeypatch.setattr(task_cost, "_running_children_cpu_ns", lambda: list(running))

    def finishes():
        running.clear()
        ended.children_user = 6.0

    _, cost = _measured(finishes)()
    assert json.loads(cost)["query"]["cpu_ns"] == 1_000_000_000


@pytest.mark.parametrize(("listed", "misleading"), [(None, True), ([], False)])
def test_a_running_child_misleads_only_where_it_cannot_be_read(monkeypatch, listed, misleading):
    from batcher.dist.executors.ray_runtime import task_cost

    monkeypatch.setattr(task_cost, "_running_children_cpu_ns", lambda: listed)
    monkeypatch.setattr(task_cost.multiprocessing, "active_children", lambda: ["a pool's child"])
    _, cost = _measured(_burn)()
    assert json.loads(cost)["task"]["child_processes"] is misleading
