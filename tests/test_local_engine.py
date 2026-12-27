"""Running a downloaded model without another program: finding it, starting it, stopping it.

A small Python program stands in for llama.cpp's ``llama-server``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import httpx
import pytest

from dataset_wrangler.core.config import AppSettings, LLMSettings
from dataset_wrangler.core.llm import LLMCancelled, LLMClient, LLMError, local_engine
from dataset_wrangler.core.llm.local_engine import (
    LocalEngine,
    find_engine,
    find_models,
    suggested_model,
)
from dataset_wrangler.ui.session import Session

FAKE = '''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, context, model = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
text = open(model, encoding="utf-8").read()
if text.startswith("fail:"):
    print(text[5:], flush=True)
    sys.exit(1)
ready = time.time() + (60 if text == "slow" else 0.2)
class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        self.send_response(code); self.send_header("Content-Type", kind); self.end_headers()
        self.wfile.write(body.encode())
    def do_GET(self):
        self.reply(200 if time.time() > ready else 503, "{}")
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers["Authorization"] != "Bearer " + os.environ["LLAMA_API_KEY"]:
            return self.reply(401, "{}")
        chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices":
                 [{"index": 0, "delta": {"content": f"{os.getpid()} {context}"}, "finish_reason": "stop"}]}
        self.reply(200, "data: " + json.dumps(chunk) + "\\n\\ndata: [DONE]\\n\\n", "text/event-stream")
    def log_message(self, *args): pass
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''

ASK = [{"role": "user", "content": "?"}]


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """A computer with LM Studio's folders; everything in them is up to the test."""
    monkeypatch.setattr(local_engine, "_lm_studio_home", lambda: tmp_path / "lms")
    monkeypatch.setattr(local_engine, "_hugging_face_cache", lambda: tmp_path / "hub")
    monkeypatch.setattr(local_engine.shutil, "which", lambda name: None)
    return tmp_path


@pytest.fixture
def fake(home, monkeypatch):
    """An installed engine; the returned function writes a model file for it."""
    script = home / "fake_server.py"
    script.write_text(FAKE, encoding="utf-8")
    _install(home, "llama.cpp-cuda-1.0.0")
    monkeypatch.setattr(
        local_engine, "_command",
        lambda program, model, port, context: [
            sys.executable, str(script), str(port), str(context), str(model)],
    )

    def model(text: str = "") -> str:
        path = home / "model.gguf"
        path.write_text(text, encoding="utf-8")
        return str(path)

    return model


def _install(home: Path, backend: str, manifest: dict | None = None) -> Path:
    program = home / "lms" / "extensions" / "backends" / backend / local_engine._PROGRAM
    program.parent.mkdir(parents=True)
    program.write_bytes(b"")
    if manifest is not None:
        (program.parent / "backend-manifest.json").write_text(json.dumps(manifest), "utf-8")
    return program


def _gguf(path: Path, *words: str, size: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + " ".join(words).encode() + b"\0" * size)
    return path


def _alive(pid: int) -> bool:
    if os.name != "nt":
        return Path(f"/proc/{pid}").exists()
    listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True)
    return str(pid).encode() in listed.stdout


# -- finding --------------------------------------------------------------------------------


def test_the_newest_engine_is_used(home) -> None:
    assert find_engine() is None
    _install(home, "llama.cpp-win-cuda12-avx2-2.9.1")
    newest = _install(home, "llama.cpp-win-cuda12-avx2-2.10.0")
    (home / "lms/extensions/backends/llama.cpp-win-avx2-9.0.0").mkdir()  # has no llama-server
    assert find_engine() == newest


def test_an_engine_on_the_path_is_the_second_choice(home, monkeypatch) -> None:
    monkeypatch.setattr(local_engine.shutil, "which", lambda name: "/opt/llama-server")
    assert find_engine() == Path("/opt/llama-server")
    assert find_engine() != _install(home, "llama.cpp-1.0.0") == find_engine()


def test_only_models_that_can_chat_are_listed(home) -> None:
    chat = "tokenizer.chat_template"
    downloads = home / "elsewhere"
    (home / "lms").mkdir()
    (home / "lms/settings.json").write_text(json.dumps({"downloadsFolder": str(downloads)}), "utf-8")
    _gguf(downloads / "a/good/good.gguf", chat, size=500)
    _gguf(downloads / "a/good/mmproj-good.gguf", chat)
    _gguf(downloads / "a/embed/embed.gguf", chat, "qwen3.pooling_type")
    _gguf(downloads / "a/base/base.gguf")
    (downloads / "a/base/broken.gguf").write_bytes(b"")
    _gguf(downloads / "a/big/big-00001-of-00002.gguf", chat, size=1000)
    _gguf(downloads / "a/big/big-00002-of-00002.gguf", size=2000)
    _gguf(downloads / "a/half/half-00001-of-00002.gguf", chat)  # still being downloaded
    _gguf(home / "hub/models--x--y/snapshots/1/hub.gguf", chat, size=100)
    _gguf(home / "hub/models--x--y/snapshots/2/good.gguf", chat, size=500)  # the same model again

    models = find_models()

    assert [m.name for m in models] == ["hub", "good", "big"]
    assert models[2].size > 3000
    assert models[2].path.name == "big-00001-of-00002.gguf"


def test_no_models_and_no_lm_studio(home) -> None:
    assert find_models() == []
    assert suggested_model([]) is None


def test_a_model_that_answers_quickly_is_suggested() -> None:
    sizes = [1, 5, 5.6, 18]
    models = [local_engine.LocalModel(Path(f"{s}.gguf"), int(s * 1e9)) for s in sizes]
    assert suggested_model(models) is models[2]
    assert suggested_model(models[3:]) is models[3]


def test_the_engine_finds_its_libraries_and_stays_private(home) -> None:
    program = _install(home, "llama.cpp-2.0.0", {"vendor_lib_package_names": ["cuda-v2"]})
    env = local_engine._environment(program, "secret")
    path = env["PATH" if os.name == "nt" else "LD_LIBRARY_PATH"].split(os.pathsep)
    assert path[0] == str(home / "lms/extensions/backends/vendor/cuda-v2")
    assert env["LLAMA_API_KEY"] == "secret"

    command = local_engine._command(program, Path("m.gguf"), 5, 16_384)
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "secret" not in " ".join(command)  # other users can read command lines


# -- running --------------------------------------------------------------------------------


@pytest.fixture
def client(fake):
    client = LLMClient(LLMSettings(run_in_app=True, model_file=fake()))
    yield client
    client.close()


def test_the_model_is_started_once_and_ends_with_the_client(client) -> None:
    assert client.is_available() and client.loads_model_first
    pid, context = map(int, client.chat(ASK).split())
    assert not client.loads_model_first
    assert client.chat(ASK) == f"{pid} {context}"
    assert context == 16_384

    client.close()
    assert not _alive(pid)
    with pytest.raises(LLMCancelled):
        client.chat(ASK)


def test_the_memory_can_be_freed_between_two_questions(client, monkeypatch) -> None:
    assert client.loaded_model == ""
    written = []
    first = client.chat(ASK, on_text=written.append)
    assert written[-1] == first and client.loaded_model == "model"
    client.unload()
    assert client.loaded_model == "" and client.loads_model_first
    assert not _alive(int(first.split()[0]))
    assert client.chat(ASK) != first  # loaded again
    # After a while without questions the engine lets go of the memory by itself.
    monkeypatch.setattr(local_engine, "_IDLE_SECONDS", -1)
    assert client.loaded_model == ""


def test_strangers_cannot_use_the_model(client) -> None:
    client.chat(ASK)
    url = client._engine.url + "/chat/completions"
    assert httpx.post(url, json={}, trust_env=False).status_code == 401


def test_a_long_request_gets_a_bigger_context(client) -> None:
    client.chat(ASK)
    assert client.chat([{"role": "user", "content": "x" * 40_000}]).split()[1] == "32768"
    assert client.chat(ASK).split()[1] == "32768"  # no going back and forth


def test_a_crashed_model_is_started_again(client) -> None:
    first = client.chat(ASK)
    client._engine._process.kill()
    client._engine._process.wait()
    assert client.loads_model_first
    assert client.chat(ASK) != first


@pytest.mark.parametrize("log, message", [
    ("0.01 E llama_model_load: error loading model: unknown model architecture: 'x'", "too old"),
    ("0.01 E ggml: failed to allocate buffer of size 9", "not enough free memory"),
    ("0.01 I srv start\n0.01.081.048 E llama_model_load: magic is wrong", "magic is wrong"),
    ("", "could not be started: 0x1"),
])
def test_a_model_that_does_not_start_says_why(fake, log, message) -> None:
    client = LLMClient(LLMSettings(run_in_app=True, model_file=fake("fail:" + log)))
    with pytest.raises(LLMError, match=message):
        client.chat(ASK)


def test_what_is_missing_is_named(home, fake) -> None:
    gone = LLMClient(LLMSettings(run_in_app=True, model_file=str(home / "gone.gguf")))
    assert not gone.is_available()
    with pytest.raises(LLMError, match="no longer there"):
        gone.chat(ASK)
    with pytest.raises(LLMError, match="No model has been chosen"):
        LLMClient(LLMSettings(run_in_app=True)).chat(ASK)
    find_engine().unlink()
    with pytest.raises(LLMError, match="LM Studio, which only has to be installed"):
        LLMClient(LLMSettings(run_in_app=True, model_file=fake())).chat(ASK)


def test_stopping_does_not_wait_for_the_model_to_load(fake) -> None:
    engine = LocalEngine(fake("slow"))
    with pytest.raises(LLMCancelled):
        engine.start(cancelled=lambda: True)
    pid = engine._process.pid
    assert _alive(pid)  # goes on loading for the next question
    engine.stop()
    assert not _alive(pid)


@pytest.mark.skipif(os.name != "nt", reason="uses a Windows job object")
def test_a_crash_of_the_program_leaves_no_model_in_memory(fake) -> None:
    code = textwrap.dedent(f"""
        import os, subprocess, sys
        from dataset_wrangler.core.llm import local_engine
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        local_engine._end_with_this_program(child.pid)
        print(child.pid, flush=True)
        os._exit(1)
    """)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    pid = int(run.stdout)
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(pid)


def test_only_changed_ai_settings_unload_the_model(fake) -> None:
    settings = AppSettings(llm=LLMSettings(run_in_app=True, model_file=fake()))
    session = Session(settings)
    try:
        pid = int(session.llm.chat(ASK).split()[0])
        settings.ui.language = "tr"
        session.reload_assistant()
        assert int(session.llm.chat(ASK).split()[0]) == pid
        settings.llm.run_in_app = False
        session.reload_assistant()
        assert not _alive(pid)
    finally:
        session.close()


def test_an_unreachable_server_points_to_the_other_way(home) -> None:
    client = LLMClient(LLMSettings(base_url="http://127.0.0.1:9/v1"))
    with pytest.raises(LLMError) as without:
        client.chat(ASK)
    _install(home, "llama.cpp-1.0.0")
    with pytest.raises(LLMError, match="Without another program"):
        client.chat(ASK)
    assert "Without another program" not in str(without.value)
