"""Runs a downloaded model without any other program being open.

LM Studio leaves two things on the disk that work without it: the models it downloaded (GGUF files)
and ``llama-server``, the llama.cpp program it runs them with. This module finds both, starts the
program as a child process that only this computer can reach, and stops it again. A ``llama-server``
installed by other means and models from the Hugging Face cache are found as well.
"""

from __future__ import annotations

import atexit
import json
import mmap
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import httpx

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.llm.errors import LLMCancelled, LLMError

_PROGRAM = "llama-server.exe" if os.name == "nt" else "llama-server"

# Room for the description of the data, the conversation and the answer. A survey with hundreds of
# columns needs more and gets it, at the price of memory.
_CONTEXT_SIZES = (16_384, 32_768, 65_536, 131_072)

# The program frees the memory after this long without a question and loads the model again when
# the next one comes, which takes seconds.
_IDLE_SECONDS = 600

# Of the models tried, the ones around 5 GB got every request right and still answer quickly on an
# ordinary graphics card, so the largest one up to here is suggested.
_COMFORTABLE_BYTES = 6_000_000_000


# -- what is on this computer ---------------------------------------------------------------


@dataclass(frozen=True)
class LocalModel:
    path: Path
    size: int  # bytes, all parts together

    @property
    def name(self) -> str:
        return re.sub(r"-00001-of-\d+$", "", self.path.stem)


def _lm_studio_home() -> Path:
    pointer = Path.home() / ".lmstudio-home-pointer"
    try:
        return Path(pointer.read_text(encoding="utf-8").strip())
    except OSError:
        return Path.home() / ".lmstudio"


def find_engine() -> Path | None:
    """The newest ``llama-server`` that came with LM Studio, or else the one on the PATH."""
    found = _lm_studio_home().glob(f"extensions/backends/*/{_PROGRAM}")

    def version(program: Path) -> list[int]:
        return [int(n) for n in re.findall(r"\d+", program.parent.name.rpartition("-")[2])]

    newest = max(found, key=version, default=None)
    if newest is None:
        on_path = shutil.which("llama-server")
        return Path(on_path) if on_path else None
    return newest


def find_models() -> list[LocalModel]:
    """Every downloaded model that can hold a conversation, smallest first."""
    home = _lm_studio_home()
    try:
        settings = json.loads((home / "settings.json").read_text(encoding="utf-8"))
        downloads = Path(settings["downloadsFolder"])
    except (OSError, ValueError, KeyError, TypeError):
        downloads = home / "models"
    found = {}
    for path in [*downloads.rglob("*.gguf"), *_hugging_face_cache().glob("*/snapshots/*/**/*.gguf")]:
        part = re.search(r"-(\d+)-of-(\d+)$", path.stem)
        if "mmproj" in path.name.lower() or (part and int(part[1]) != 1):
            continue  # an add-on for reading images; a later part of a model already listed
        try:
            if not is_chat_model(path):
                continue
            count = int(part[2]) if part else 1
            size = sum(
                path.with_name(path.name.replace("-00001-of-", f"-{n:05}-of-")).stat().st_size
                for n in range(1, count + 1)
            )
        except OSError:
            continue  # incomplete, or being moved or deleted right now
        model = LocalModel(path, size)
        found.setdefault((model.name, size), model)  # the same file can be in both places
    return sorted(found.values(), key=lambda m: (m.size, m.name))


def _hugging_face_cache() -> Path:
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return Path(os.environ.get("HF_HUB_CACHE") or home / "hub")


def is_chat_model(path: Path) -> bool:
    """Whether a GGUF file says how to hold a conversation, and is not made for embeddings."""
    with open(path, "rb") as file:
        if file.read(4) != b"GGUF":
            return False
        size = os.fstat(file.fileno()).st_size
        # The description comes before the weights; the longest part of it is the vocabulary.
        with mmap.mmap(file.fileno(), min(size, 64 << 20), access=mmap.ACCESS_READ) as head:
            return (head.find(b"tokenizer.chat_template") != -1
                    and head.find(b".pooling_type") == -1)


def suggested_model(models: list[LocalModel]) -> LocalModel | None:
    comfortable = [m for m in models if m.size <= _COMFORTABLE_BYTES]
    return comfortable[-1] if comfortable else next(iter(models), None)


# -- running it -----------------------------------------------------------------------------


class LocalEngine:
    """One model in one ``llama-server`` process, started when it is first needed.

    Used from worker threads; :meth:`stop` may be called from any thread and is final.
    """

    def __init__(self, model_file: str, engine_file: str = "") -> None:
        self._model = Path(model_file) if model_file else None
        self._program = Path(engine_file) if engine_file else None
        # Without a key, any web page open in a browser could use the model.
        self.api_key = secrets.token_hex(16)
        self.url = ""
        self._context = 0
        self._ready = False
        self._used = 0.0  # when the last answer ended
        self._stopped = threading.Event()
        self._starting = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._log = tempfile.TemporaryFile()

    def can_start(self) -> bool:
        return bool(self._model and self._model.is_file() and (self._program or find_engine()))

    def is_ready(self) -> bool:
        return self._ready and self._process is not None and self._process.poll() is None

    def start(self, tokens: int = 0, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Return once the model can answer a request of up to ``tokens`` tokens.

        When ``cancelled`` turns true the model goes on loading, ready for the next request.
        """
        with self._starting:
            if self._stopped.is_set():
                raise LLMCancelled(tr("assistant.stopped"))
            context = next((c for c in _CONTEXT_SIZES if c >= tokens), _CONTEXT_SIZES[-1])
            if self._process is None or self._process.poll() is not None or context > self._context:
                self._launch(context)
            if not self._ready:
                self._wait(cancelled)

    @property
    def loaded_model(self) -> str:
        """The name of the model that takes up memory right now, if any."""
        idle = time.monotonic() - self._used > _IDLE_SECONDS  # it has let go of the memory itself
        if self._model is None or idle or not self.is_ready():
            return ""
        return LocalModel(self._model, 0).name

    def used(self) -> None:
        """Note that the model has just been busy; its idle time begins now."""
        self._used = time.monotonic()

    def unload(self) -> None:
        """Free the memory. The next question loads the model again."""
        with self._starting:
            self._end_process()

    def stop(self) -> None:
        self._stopped.set()
        self._end_process()

    def _end_process(self) -> None:
        self._ready = False
        if self._process is not None:
            self._process.kill()
            self._process.wait(10)
        atexit.unregister(self._end_process)

    def _launch(self, context: int) -> None:
        self._end_process()
        if self._model is None:
            raise LLMError(tr("engine.no_model"))
        if not self._model.is_file():
            raise LLMError(tr("engine.model_gone", path=self._model))
        program = self._program or find_engine()
        if program is None:
            raise LLMError(tr("engine.not_found"))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url, self._context = f"http://127.0.0.1:{port}/v1", context
        self._log.seek(0)
        self._log.truncate()
        try:
            self._process = subprocess.Popen(
                _command(program, self._model, port, context),
                stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log,
                env=_environment(program, self.api_key),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise LLMError(tr("engine.failed", error=exc)) from exc
        atexit.register(self._end_process)
        _end_with_this_program(self._process.pid)

    def _wait(self, cancelled: Callable[[], bool]) -> None:
        assert self._process is not None
        health = self.url.removesuffix("/v1") + "/health"
        # Windows takes two seconds to notice that nothing listens on a port yet.
        patience = httpx.Timeout(2, connect=0.2)
        while True:
            if self._stopped.is_set():
                self._end_process()
            if self._stopped.is_set() or cancelled():
                raise LLMCancelled(tr("assistant.stopped"))
            if self._process.poll() is not None:
                raise LLMError(self._why_it_ended(self._process.returncode))
            try:
                if httpx.get(health, timeout=patience, trust_env=False).status_code == 200:
                    self._ready = True
                    self.used()
                    return
            except httpx.HTTPError:
                pass  # not listening yet
            time.sleep(0.1)

    def _why_it_ended(self, code: int) -> str:
        self._log.seek(0)
        lines = self._log.read().decode("utf-8", "replace").splitlines()
        text = "\n".join(lines).lower()
        if "unknown model architecture" in text:
            return tr("engine.too_old")
        if "out of memory" in text or "failed to allocate" in text or "unable to allocate" in text:
            return tr("engine.no_memory")
        errors = [line for line in lines if re.search(r"\bE\b|error", line)]
        detail = re.sub(r"^[\d.]+ E \S*\s*", "", errors[0]).strip() if errors else ""
        return tr("engine.failed", error=detail or f"{code & 0xFFFFFFFF:#x}")


def _command(program: Path, model: Path, port: int, context: int) -> list[str]:
    # How much of the model goes to the graphics card is left to the program, which looks at the
    # memory that is free.
    return [
        str(program), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(context), "--parallel", "1", "--jinja", "--no-webui", "--no-mmproj",
        "--offline", "--sleep-idle-seconds", str(_IDLE_SECONDS),
    ]


def _environment(program: Path, api_key: str) -> dict[str, str]:
    """The program's environment: its key, and where LM Studio keeps the CUDA libraries."""
    env = {**os.environ, "LLAMA_API_KEY": api_key}
    try:
        manifest = json.loads((program.parent / "backend-manifest.json").read_text(encoding="utf-8"))
        folders = [program.parent.parent / "vendor" / name
                   for name in manifest.get("vendor_lib_package_names", [])]
    except (OSError, ValueError, AttributeError, TypeError):
        folders = []
    if folders:
        variable = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[variable] = os.pathsep.join([*map(str, folders), env.get(variable, "")])
    return env


@lru_cache(maxsize=1)
def _job() -> int:
    """A Windows job object: whatever is in it ends when this program ends, even by a crash."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6),
            ("MemoryLimits", ctypes.c_size_t * 4),
        ]

    kernel = _kernel32()
    job = kernel.CreateJobObjectW(None, None)
    limits = Extended()
    limits.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    # 9 = JobObjectExtendedLimitInformation
    kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    return job


def _kernel32():  # noqa: ANN202 - a ctypes library
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD
    ]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel


def _end_with_this_program(pid: int) -> None:
    """Make sure a crash of this program does not leave gigabytes of model in memory."""
    if os.name != "nt":
        return
    kernel = _kernel32()
    process = kernel.OpenProcess(0x0101, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
    if process:
        kernel.AssignProcessToJobObject(_job(), process)
        kernel.CloseHandle(process)
