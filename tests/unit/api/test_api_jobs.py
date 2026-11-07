"""Background jobs: states, stages, failures, the max_concurrent_jobs limit and the bounded queue."""

from __future__ import annotations

import threading
import time

import pytest

from trustqa.api.jobs import JobManager, QueueFull
from trustqa.api.models import IndexResult, IndexSummary, JobKind, JobState
from trustqa.exceptions import IndexError_


def _wait(jm: JobManager, job_id: str, timeout: float = 10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        st = jm.get(job_id)
        if st.state in (JobState.DONE, JobState.FAILED):
            return st
        time.sleep(0.01)
    raise AssertionError(f"{job_id} did not finish")


def test_job_runs_and_records_stages():
    jm = JobManager(workers=1)

    def work(ctx):
        ctx.stage("retrieval")
        ctx.stage("generation", evidence=3)
        return None

    st = jm.submit(JobKind.RETRIEVE, work, {"query": "q"})
    assert st.state is JobState.QUEUED and st.job_id.startswith("JOB_") and st.params == {"query": "q"}
    done = _wait(jm, st.job_id)
    assert done.state is JobState.DONE and done.error is None
    assert [s.stage for s in done.stages] == ["retrieval", "generation"] and done.stage == "generation"
    assert done.stages[1].detail == {"evidence": 3}
    assert done.started_at and done.finished_at and done.finished_at >= done.started_at
    jm.shutdown()


def test_failure_is_reported_with_code_and_stage():
    jm = JobManager(workers=1)

    def work(ctx):
        ctx.stage("retrieval")
        raise IndexError_("no index has been built", details={"root": "x"})

    st = _wait(jm, jm.submit(JobKind.ASK, work).job_id)
    assert st.state is JobState.FAILED and st.stage == "retrieval"
    assert st.error.code == "INDEX_ERROR" and "no index" in st.error.message and st.error.details == {"root": "x"}

    st2 = _wait(jm, jm.submit(JobKind.ASK, lambda ctx: 1 / 0).job_id)
    assert st2.error.code == "INTERNAL_ERROR" and "ZeroDivisionError" in st2.error.message
    jm.shutdown()


def test_one_job_at_a_time_and_fifo_queue_positions():
    jm = JobManager(workers=1)
    gate = threading.Event()
    running = []

    def blocker(ctx):
        running.append("a")
        gate.wait(5)

    def quick(name):
        def f(ctx):
            running.append(name)
        return f

    a = jm.submit(JobKind.INGEST, blocker)
    t0 = time.monotonic()
    while jm.get(a.job_id).state is not JobState.RUNNING and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    b = jm.submit(JobKind.ASK, quick("b"))
    c = jm.submit(JobKind.ASK, quick("c"))
    assert jm.get(b.job_id).state is JobState.QUEUED and jm.get(b.job_id).queue_position == 1
    assert jm.get(c.job_id).queue_position == 2
    assert jm.counts()["running"] == 1 and jm.counts()["queued"] == 2
    gate.set()
    _wait(jm, c.job_id)
    assert running == ["a", "b", "c"]                       # never concurrent, FIFO
    jm.shutdown()


def test_queue_is_bounded():
    jm = JobManager(workers=1, max_queued=2)
    gate = threading.Event()
    jm.submit(JobKind.INGEST, lambda ctx: gate.wait(5))
    jm.submit(JobKind.ASK, lambda ctx: None)
    with pytest.raises(QueueFull):
        jm.submit(JobKind.ASK, lambda ctx: None)
    gate.set()
    jm.shutdown()


def test_history_is_pruned_and_results_listed_on_request():
    jm = JobManager(workers=1, history=2)
    ids = []
    for _ in range(4):
        ids.append(jm.submit(JobKind.INDEX, lambda ctx: IndexResult(index=IndexSummary(index_build_id="IDX_x"))).job_id)
        _wait(jm, ids[-1])
    kept = [s.job_id for s in jm.list()]
    assert kept == [ids[3], ids[2]]                         # newest first, older finished jobs pruned
    assert jm.get(ids[0]) is None
    assert all(s.result is None for s in jm.list())
    assert jm.list(include_results=True)[0].result.index.index_build_id == "IDX_x"
    jm.shutdown()
