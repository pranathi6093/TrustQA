"""In-process background jobs: queued -> running -> done | failed, with the current stage.

Everything that loads models or writes the index (ingestion, indexing, retrieval, questions) runs
here, never inside an HTTP request. ``workers`` = ``limits.max_concurrent_jobs`` (1 on the target
laptop), so at most that many jobs run at once and the rest wait in FIFO order. The queue is
bounded (``api.max_queued_jobs``): a further submission raises ``QueueFull`` (HTTP 429).

Jobs live in memory only: they are lost when the backend restarts (documents, extraction records,
the index and the LLM response cache are on disk and persist).
"""

from __future__ import annotations

import queue
import threading
import traceback
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from trustqa.memory import release_memory

from trustqa.api.models import JobError, JobKind, JobState, JobStatus, StageEvent
from trustqa.exceptions import TrustQAError
from trustqa.logging_utils import get_logger

log = get_logger("api.jobs")


class QueueFull(Exception):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def new_job_id() -> str:
    return f"JOB_{uuid.uuid4().hex}"


def error_from_exception(e: BaseException) -> JobError:
    if isinstance(e, TrustQAError):
        return JobError(code=e.code, message=e.message, details=_jsonable(e.details))
    return JobError(code="INTERNAL_ERROR", message=f"{type(e).__name__}: {str(e)[:500]}")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


@dataclass
class Job:
    job_id: str
    kind: JobKind
    fn: Callable[["JobContext"], Any]
    params: dict[str, Any]
    state: JobState = JobState.QUEUED
    stages: list[StageEvent] = field(default_factory=list)
    created_at: datetime = field(default_factory=_now)
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    result: Any = None
    error: Optional[JobError] = None


class JobContext:
    """Handed to the job function; ``stage()`` records the current pipeline stage."""

    def __init__(self, manager: "JobManager", job: Job) -> None:
        self._manager = manager
        self.job = job

    def stage(self, name: str, **detail: Any) -> None:
        with self._manager._lock:
            self.job.stages.append(StageEvent(stage=name, started_at=_now(), detail=_jsonable(detail)))
        log.info("job %s (%s): %s %s", self.job.job_id, self.job.kind.value, name, detail or "")


class JobManager:
    def __init__(self, workers: int = 1, max_queued: int = 20, history: int = 100) -> None:
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.workers = workers
        self.max_queued = max_queued
        self.history = history
        self._lock = threading.RLock()
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._queue: "queue.Queue[Optional[Job]]" = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._stopped = False

    # ------------------------------------------------------------------ lifecycle
    def _ensure_workers(self) -> None:
        if self._threads:
            return
        for i in range(self.workers):
            t = threading.Thread(target=self._worker, name=f"trustqa-job-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def shutdown(self, wait: bool = False, timeout: Optional[float] = None) -> None:
        self._stopped = True
        for _ in self._threads:
            self._queue.put(None)
        if wait:
            for t in self._threads:
                t.join(timeout)

    # ------------------------------------------------------------------ submit / query
    def submit(self, kind: JobKind, fn: Callable[[JobContext], Any], params: Optional[dict] = None) -> JobStatus:
        with self._lock:
            if self._stopped:
                raise QueueFull("the job manager is shutting down")
            active = sum(1 for j in self._jobs.values() if j.state in (JobState.QUEUED, JobState.RUNNING))
            if active >= self.max_queued:
                raise QueueFull(f"{active} jobs are queued or running (api.max_queued_jobs={self.max_queued})")
            job = Job(new_job_id(), kind, fn, _jsonable(params or {}))
            self._jobs[job.job_id] = job
            self._prune()
            self._ensure_workers()
            self._queue.put(job)
            log.info("job %s (%s) queued", job.job_id, kind.value)
            return self._status(job)

    def get(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._status(job) if job else None

    def list(self, include_results: bool = False) -> list[JobStatus]:
        with self._lock:
            out = [self._status(j) for j in reversed(self._jobs.values())]
        if not include_results:
            out = [s.model_copy(update={"result": None}) for s in out]
        return out

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {s.value: 0 for s in JobState}
            for j in self._jobs.values():
                out[j.state.value] += 1
            return out

    # ------------------------------------------------------------------ internals
    def _status(self, job: Job) -> JobStatus:
        pos = None
        if job.state is JobState.QUEUED:
            queued = [j for j in self._jobs.values() if j.state is JobState.QUEUED]
            pos = next((i for i, j in enumerate(queued, start=1) if j.job_id == job.job_id), None)
        return JobStatus(job_id=job.job_id, kind=job.kind, state=job.state,
                         stage=job.stages[-1].stage if job.stages else None, stages=list(job.stages),
                         created_at=job.created_at, started_at=job.started_at, finished_at=job.finished_at,
                         queue_position=pos, params=dict(job.params), result=job.result, error=job.error)

    def _prune(self) -> None:
        finished = [j for j in self._jobs.values() if j.state in (JobState.DONE, JobState.FAILED)]
        for j in finished[: max(0, len(finished) - self.history)]:
            del self._jobs[j.job_id]

    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            with self._lock:
                job.state = JobState.RUNNING
                job.started_at = _now()
            ctx = JobContext(self, job)
            try:
                result = job.fn(ctx)
                with self._lock:
                    job.result = result
                    job.state = JobState.DONE
            except BaseException as e:  # noqa: BLE001 - every failure is reported on the job
                log.error("job %s (%s) failed: %s\n%s", job.job_id, job.kind.value, e, traceback.format_exc())
                with self._lock:
                    job.error = error_from_exception(e)
                    job.state = JobState.FAILED
            finally:
                with self._lock:
                    job.finished_at = _now()
                    self._prune()
                release_memory()          # give a finished job's peak memory back to the OS
