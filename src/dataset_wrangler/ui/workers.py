"""Background workers so the GUI never blocks on IO, profiling, or LLM calls.

Uses ``QThreadPool`` + ``QRunnable``. Each worker communicates results back to the GUI thread via
signals only — never by touching widgets directly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.progress import Task, running

# QThreadPool takes ownership of a QRunnable, but the separate signals QObject can be garbage
# collected before its queued emit is delivered. Holding a strong reference until the worker
# finishes prevents the "Signal source has been deleted" race.
_ACTIVE: set[QRunnable] = set()


def run_worker(worker: QRunnable, pool: QThreadPool | None = None) -> None:
    """Start ``worker`` on ``pool`` (default: global) while keeping it alive until it finishes."""
    _ACTIVE.add(worker)
    signals = getattr(worker, "signals", None)
    if signals is not None:
        signals.finished.connect(lambda *_: _ACTIVE.discard(worker))
        if hasattr(signals, "failed"):
            signals.failed.connect(lambda *_: _ACTIVE.discard(worker))
    (pool or QThreadPool.globalInstance()).start(worker)


class _WorkerSignals(QObject):
    finished = Signal(object)      # result payload
    failed = Signal(str)           # error message
    progress = Signal(str)         # status text


class CallableWorker(QRunnable):
    """Runs ``fn(*args, **kwargs)`` off-thread and emits ``finished`` or ``failed``.

    With a ``task``, the work reports its progress there and can be cancelled. A signal arrives even
    then; the receiver has to look at ``task.cancelled``.
    """

    def __init__(
        self, fn: Callable[..., Any], *args: Any, task: Task | None = None, **kwargs: Any
    ) -> None:
        super().__init__()
        self._task = task or Task()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.signals = _WorkerSignals()

    @Slot()
    def run(self) -> None:  # pragma: no cover - exercised via the GUI/thread pool
        try:
            with running(self._task):
                result = self._fn(*self._args, **self._kwargs)
        except Exception as exc:  # surface any failure to the UI as a message
            self.signals.failed.emit(explain(exc))
        else:
            self.signals.finished.emit(result)


class _StreamSignals(QObject):
    chunk = Signal(str)            # a piece of streamed text
    finished = Signal(str)         # the complete text
    failed = Signal(str)


class StreamWorker(QRunnable):
    """Consumes a text-chunk iterator (e.g. an LLM stream) and re-emits chunks on the GUI thread."""

    def __init__(self, stream_factory: Callable[[], Iterator[str]]) -> None:
        super().__init__()
        self._stream_factory = stream_factory
        self.signals = _StreamSignals()

    @Slot()
    def run(self) -> None:  # pragma: no cover - exercised via the GUI/thread pool
        parts: list[str] = []
        try:
            for chunk in self._stream_factory():
                parts.append(chunk)
                self.signals.chunk.emit(chunk)
        except Exception as exc:
            self.signals.failed.emit(explain(exc))
        else:
            self.signals.finished.emit("".join(parts))
