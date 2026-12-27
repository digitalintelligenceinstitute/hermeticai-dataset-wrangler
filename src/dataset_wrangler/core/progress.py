"""Lets a long computation say how far it is, and stop when nobody waits for its result any more.

The computation runs in a worker thread and knows nothing about windows: now and then it calls
:func:`checkpoint`. Whoever started it holds the :class:`Task`, reads the progress from it and may
cancel it. Without a task, e.g. in a script or a test, a checkpoint does nothing.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class Cancelled(Exception):
    """Raised inside a computation whose task has been cancelled."""


class Task:
    """One piece of background work, seen from outside."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        #: What is being done right now, in the language of the user; may be empty.
        self.note = ""
        #: How much is done, from 0 to 1; None if that is not known.
        self.fraction: float | None = None
        self._start, self._size = 0.0, 1.0  # the part of the whole that is being worked on

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()

    def report(self, fraction: float | None) -> None:
        if fraction is not None:
            self.fraction = self._start + self._size * min(1.0, max(0.0, fraction))


_current: ContextVar[Task | None] = ContextVar("current_task", default=None)


@contextmanager
def running(task: Task) -> Iterator[Task]:
    """Everything called inside reports to ``task`` and stops when it is cancelled."""
    token = _current.set(task)
    try:
        yield task
    finally:
        _current.reset(token)


def is_cancelled() -> bool:
    task = _current.get()
    return task is not None and task.cancelled


def checkpoint(fraction: float | None = None, note: str | None = None) -> None:
    """Report progress, and give up here if the task has been cancelled."""
    task = _current.get()
    if task is None:
        return
    if task.cancelled:
        raise Cancelled
    if note is not None:
        task.note = note
    task.report(fraction)


@contextmanager
def part(number: int, count: int) -> Iterator[None]:
    """What is reported inside is part ``number`` (from 0) of ``count`` equal parts."""
    task = _current.get()
    if task is None or count <= 1:
        yield
        return
    start, size = task._start, task._size
    task._start, task._size = start + size * number / count, size / count
    if number:
        task.report(0.0)
    try:
        yield
    finally:
        task._start, task._size = start, size
