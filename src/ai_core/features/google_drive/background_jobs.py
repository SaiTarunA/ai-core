"""Background work on Drive files, in this process only (no shared store): one task per site and
file, at most MAX_JOBS_PER_PROCESS reading at once, and the files that could not be read (not read
again until they change). Another process may read the same file at the same time: same result,
written twice."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from ai_core.context import RequestContext
from ai_core.errors import AICoreError
from ai_core.features.google_drive.constants import MAX_JOBS_PER_PROCESS, MAX_REMEMBERED_FAILURES

# The work: given an event to set once the file is indexed (searches need no more), do everything.
Work = Callable[[asyncio.Event], Awaitable[None]]


@dataclass
class FileJob:
    task: asyncio.Task[None]
    indexed: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(frozen=True)
class FileFailure:
    """A revision of a file that could not be read, and why."""

    revision: str
    error: type[AICoreError]
    message: str


class FileJobs:
    """One per process: create it once in the transport layer and pass it to every DriveService."""

    def __init__(
        self, max_running: int = MAX_JOBS_PER_PROCESS, max_failures: int = MAX_REMEMBERED_FAILURES
    ) -> None:
        self._jobs: dict[tuple[str, str], FileJob] = {}
        self._failures: OrderedDict[tuple[str, str], FileFailure] = OrderedDict()
        self._max_running = max_running
        self._max_failures = max_failures
        self._slots: asyncio.Semaphore | None = None  # made in the running loop, on first use

    def get(self, ctx: RequestContext, file_id: str) -> FileJob | None:
        return self._jobs.get((ctx.site_id, file_id))

    def start(self, ctx: RequestContext, file_id: str, work: Work) -> FileJob:
        key = (ctx.site_id, file_id)
        indexed = asyncio.Event()
        job = FileJob(asyncio.create_task(work(indexed)), indexed)
        self._jobs[key] = job

        def finished(task: asyncio.Task[None]) -> None:
            if self._jobs.get(key) is job:
                del self._jobs[key]
            if not task.cancelled():
                task.exception()  # the work logs its own failures; mark this one as seen

        job.task.add_done_callback(finished)
        return job

    def failure(self, ctx: RequestContext, file_id: str, revision: str) -> FileFailure | None:
        """Why this revision of the file could not be read, if it could not."""
        failure = self._failures.get((ctx.site_id, file_id))
        return failure if failure is not None and failure.revision == revision else None

    def remember_failure(self, ctx: RequestContext, file_id: str, revision: str, error: AICoreError) -> None:
        key = (ctx.site_id, file_id)
        self._failures[key] = FileFailure(revision, type(error), error.message)
        self._failures.move_to_end(key)
        while len(self._failures) > self._max_failures:
            self._failures.popitem(last=False)  # the oldest

    @asynccontextmanager
    async def slot(self) -> AsyncGenerator[None, None]:
        """Held while a file is read: at most `max_running` at once in this process."""
        if self._slots is None:
            self._slots = asyncio.Semaphore(self._max_running)
        async with self._slots:
            yield

    async def wait(self, job: FileJob, *, indexed_only: bool, timeout: float) -> bool:
        """Wait up to `timeout` s for the job to finish (or, with `indexed_only`, for the file to be
        indexed). True when it did; the job's error is raised if it failed."""
        waiters: set[asyncio.Future[object]] = {job.task}  # type: ignore[arg-type]
        indexed = asyncio.ensure_future(job.indexed.wait()) if indexed_only else None
        if indexed is not None:
            waiters.add(indexed)  # type: ignore[arg-type]
        try:
            done, _ = await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if indexed is not None and not indexed.done():
                indexed.cancel()
        if job.task in done:
            job.task.result()
        return bool(done)
