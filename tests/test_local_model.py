"""How the app copes with real local models.

The replies and errors below were recorded from LM Studio 0.4 with Gemma 4 E4B and Qwen 3.5 9B.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import polars as pl
import pytest

from dataset_wrangler.core.codebook import build_data_dictionary
from dataset_wrangler.core.codebook.enrich import enrich_dictionary
from dataset_wrangler.core.config import LLMSettings, load_settings
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.llm import (
    Assistant,
    LLMCancelled,
    LLMClient,
    LLMConnectionError,
    LLMError,
)
from dataset_wrangler.core.llm.prompts import build_system_prompt
from dataset_wrangler.core.llm.replies import extract_json
from dataset_wrangler.core.profiling import profile_dataset
from dataset_wrangler.core.quality.text_clustering import label_clusters
from dataset_wrangler.core.transform.commands import FilterRows, ParseDates


class FakeServer:
    """An OpenAI-compatible server that streams ``chunks`` or answers with an error."""

    def __init__(self) -> None:
        self.answers: list[str] = []
        self.finish = "stop"
        self.error: tuple[int, dict] | None = None
        self.requests: list[dict] = []
        self.sent = 0
        self.strict = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append(json.loads(body))
                error = outer.error
                if outer.strict and "reasoning_effort" in outer.requests[-1]:
                    error = (400, {"error": {"message": "Unknown field reasoning_effort"}})
                if error:
                    self.send_response(error[0])
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(error[1]).encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                text = outer.answers.pop(0)
                pieces = [text[i:i + 7] for i in range(0, len(text), 7)]
                for i, piece in enumerate(pieces or [""]):
                    last = i >= len(pieces) - 1
                    chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                             "choices": [{"index": 0, "delta": {"content": piece},
                                          "finish_reason": outer.finish if last else None}]}
                    try:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    except OSError:  # the client hung up
                        return
                    outer.sent += 1
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


@pytest.fixture
def client(server) -> LLMClient:
    return LLMClient(LLMSettings(base_url=server.url))


@pytest.fixture
def survey() -> Dataset:
    return Dataset.from_frame(pl.DataFrame({
        "sehir": ["İzmir", "izmir", "IZMIR", "Ankara", "ankara", "Bursa"],
        "yanit": ["Hiç", "Az", "Orta", "Çok", "Pek çok", "Hiç"],
        "m1": [1, 2, 99, 4, 5, 3],
    }), name="s")


ASK = [{"role": "user", "content": "?"}]


def _proposal(op: str, params: dict, **texts: str) -> str:
    entry = {"op": op, "params": params, **texts}
    return "```json\n" + json.dumps({"message": "m", "commands": [entry]}, ensure_ascii=False) + "\n```"


# -- talking to the server ------------------------------------------------------------------


def test_a_running_server_is_never_called_unreachable(server, client) -> None:
    server.error = (400, {"error": {"message": "No models loaded. Please load a model in the "
                                    "developer page or use the 'lms load' command.",
                                    "type": "invalid_request_error", "param": "model"}})
    with pytest.raises(LLMError, match="no model is loaded") as caught:
        client.chat(ASK)
    assert not isinstance(caught.value, LLMConnectionError)

    server.error = (400, {"error": "The number of tokens to keep from the initial prompt is greater "
                                   "than the context length."})
    with pytest.raises(LLMError, match="larger context length"):
        client.chat(ASK)
    server.error = (500, {"error": {"message": "engine crashed"}})
    with pytest.raises(LLMError, match="engine crashed"):
        client.chat(ASK)


def test_no_server_at_all() -> None:
    with pytest.raises(LLMConnectionError, match="127.0.0.1:9"):
        LLMClient(LLMSettings(base_url="http://127.0.0.1:9/v1")).chat(ASK)


def test_answers_that_break_off(server, client) -> None:
    server.finish = "length"
    server.answers = ['```json\n{"message": "half a prop', "A long expl", ""]
    with pytest.raises(LLMError, match="broke off"):
        client.chat(ASK)
    assert client.chat(ASK) == "A long expl …"  # words can still be read
    with pytest.raises(LLMError, match="broke off"):  # all tokens went into thinking
        client.chat(ASK)
    server.finish, server.answers = "stop", [" "]
    with pytest.raises(LLMError, match="empty answer"):
        client.chat(ASK)


def test_thinking_is_not_part_of_the_answer(server, client) -> None:
    server.answers = ["<think>\nThe user wants a label.\n</think>\n\nUlaşım sorunları"]
    assert client.chat(ASK) == "Ulaşım sorunları"


def test_skipping_the_thinking_is_only_a_wish(server, client) -> None:
    server.answers = ["a", "b"]
    client.chat(ASK, think=False)
    assert server.requests[-1]["reasoning_effort"] == "none"
    client.chat(ASK)
    assert "reasoning_effort" not in server.requests[-1]

    server.strict = True  # a server that rejects options it does not know
    server.answers = ["c", "d"]
    assert client.chat(ASK, think=False) == "c"
    before = len(server.requests)
    assert client.chat(ASK, think=False) == "d"
    assert len(server.requests) == before + 1  # not tried again


def test_waiting_can_be_stopped(server, client) -> None:
    server.answers = ["word " * 200_000]
    seen = []
    with pytest.raises(LLMCancelled):
        client.chat(ASK, cancelled=lambda: seen.append(1) or len(seen) > 3)
    assert server.sent < 140_000  # the server noticed and did not write to the end


# -- reading replies ------------------------------------------------------------------------


def test_unescaped_quotes_do_not_lose_a_proposal() -> None:
    raw = ('```json\n{"message": "ok", "commands": [{"op": "code_answers", "params": {"columns": '
           '["yanit"], "codes": {"Az": 2, "Hiç": 1}, "suffix": ""}, "rationale": "Sayıya çevirir. '
           'suffix="" orijinal sütunu kaldırır, "yeni" sütun oluşturur.", "risks": "yok"}]}\n```')
    reply = Assistant.parse_reply(raw)
    assert reply.proposed[0].command.params()["codes"] == {"Az": 2, "Hiç": 1}
    assert 'suffix="" orijinal' in reply.proposed[0].rationale


@pytest.mark.parametrize("raw", [
    '{"message": "a", "commands": []}',
    'Tamam.\n{"message": "a", "commands": []}\nBaşka?',
    '```\n{"message": "a\nb", "commands": []}\n```',
])
def test_json_without_the_agreed_wrapping(raw) -> None:
    payload, _ = extract_json(raw)
    assert payload is not None and payload["commands"] == []


def test_words_stay_words() -> None:
    for text in ("En çok eksik değer **gelir** sütununda.", "Use {braces} freely."):
        reply = Assistant.parse_reply(text)
        assert reply.message == text and not reply.unusable


def test_an_unreadable_proposal_is_asked_for_again(server, client, survey) -> None:
    server.answers = ['```json\n{"message": "x", "commands": [{"op": }]}\n```',
                      _proposal("drop_columns", {"columns": ["m1"]})]
    reply = Assistant(client).ask("drop m1", profile=profile_dataset(survey))
    assert reply.proposed[0].command.columns == ["m1"]
    assert "not valid JSON" in server.requests[1]["messages"][-1]["content"]

    server.answers = ['```json\n{"commands": [}\n```'] * 2
    reply = Assistant(client).ask("drop m1")
    assert reply.proposed == [] and "commands" not in reply.message  # no raw JSON on the screen


def test_misquoted_values_are_matched_to_the_data(server, client, survey) -> None:
    server.answers = [_proposal("remap_values", {"column": "sehir", "mapping": {
        "İZMIR": "İzmir", "izmir": "İzmir", "ankara": "Ankara"}})]
    (proposal,) = Assistant(client).ask("?", profile=profile_dataset(survey)).proposed
    cities = proposal.command.apply(survey).collect()["sehir"].to_list()
    assert cities == ["İzmir", "İzmir", "İzmir", "Ankara", "Ankara", "Bursa"]


def test_values_changed_by_an_earlier_step_are_left_alone(server, client, survey) -> None:
    entries = [{"op": "clean_text", "params": {"column": "sehir", "operations": ["lower"]}},
               {"op": "remap_values", "params": {"column": "sehir", "mapping": {"bursa": "Bursa"}}}]
    server.answers = [json.dumps({"message": "m", "commands": entries})]
    reply = Assistant(client).ask("?", profile=profile_dataset(survey))
    assert reply.proposed[1].command.mapping == {"bursa": "Bursa"}  # not {"Bursa": "Bursa"}


def test_answers_merged_into_numbers_become_numbers(server, client, survey) -> None:
    codes = {"Hiç": "1", "Az": "2", "Orta": "3", "Çok": "4", "Pek çok": "5"}
    server.answers = [_proposal("remap_values", {"column": "yanit", "mapping": codes}),
                      _proposal("remap_values", {"column": "yanit", "mapping": {"Hiç": "1"}})]
    (proposal,) = Assistant(client).ask("?", profile=profile_dataset(survey)).proposed
    assert proposal.command.apply(survey).collect()["yanit"].to_list() == [1, 2, 3, 4, 5, 1]
    (partial,) = Assistant(client).ask("?", profile=profile_dataset(survey)).proposed
    assert partial.command.type_name == "remap_values"  # coding would blank the other answers


# -- what the model is told -----------------------------------------------------------------


def test_the_model_sees_every_answer_and_the_range(survey) -> None:
    prompt = build_system_prompt(profile_dataset(survey), "tr")
    for value in ("IZMIR", "Pek çok", "Orta", "max=99"):
        assert value in prompt


def test_the_prompt_stays_small(server, client) -> None:
    wide = Dataset.from_frame(pl.DataFrame({
        f"soru_{i}": [f"Oldukça uzun bir yanıt metni {j}" * 3 for j in range(8)] for i in range(60)
    }), name="wide")
    assert len(build_system_prompt(profile_dataset(wide), "tr")) < 20_000
    server.answers = ["ok"]
    history = [{"role": r, "content": f"{i} " + "x" * 900} for i in range(20)
               for r in ("user", "assistant")]
    Assistant(client).ask("son soru", history=history)
    sent = server.requests[0]["messages"]
    assert [m["role"] for m in sent] == ["system"] + ["user", "assistant"] * 2 + ["user"]
    assert sent[-2]["content"].startswith("19 ")  # the latest ones


# -- parameters as models write them --------------------------------------------------------


def test_filter_with_the_word_where(survey) -> None:
    command = FilterRows("WHERE m1 > 3 AND m1 < 99;")
    assert command.predicate == "m1 > 3 AND m1 < 99"
    assert command.apply(survey).collect()["m1"].to_list() == [4, 5]


@pytest.mark.parametrize(("fmt", "text", "expected"), [
    ("dd.mm.yyyy", "02.03.2024", "2024-03-02 00:00:00"),
    ("GG.AA.YYYY", "02.03.2024", "2024-03-02 00:00:00"),
    ("yyyy-MM-dd HH:mm:ss", "2024-03-02 10:20:30", "2024-03-02 10:20:30"),
    ("%d/%m/%y", "02/03/24", "2024-03-02 00:00:00"),
    ("day month year", "02.03.2024", "2024-03-02 00:00:00"),  # not understood: detected
])
def test_date_formats(fmt, text, expected) -> None:
    data = Dataset.from_frame(pl.DataFrame({"d": [text, "25.12.2023" if "." in text else text]}))
    assert str(ParseDates("d", fmt).apply(data).collect()["d"][0]) == expected


# -- labels, codebook, settings -------------------------------------------------------------


def test_missing_labels_are_explained(server, client) -> None:
    server.error = (400, {"error": {"message": "No models loaded."}})
    problems: list[str] = []
    assert label_clusters({0: ["a"]}, client, on_error=problems.append) == {}
    assert "no model is loaded" in problems[0]


def test_long_codebooks_are_described_in_parts(server, client) -> None:
    data = Dataset.from_frame(pl.DataFrame({f"v{i}": [1, 2, 3] for i in range(15)}), name="d")
    dictionary = build_data_dictionary(data, profile_dataset(data))
    server.answers = [
        json.dumps({"variables": {f"v{i}": {"description": f"d{i}"} for i in part}})
        for part in (range(12), range(12, 15))
    ]
    assert enrich_dictionary(dictionary, client) == 15
    assert dictionary.variables[14].description == "d14"
    server.error = (400, {"error": {"message": "No models loaded."}})
    with pytest.raises(LLMError, match="no model is loaded"):
        enrich_dictionary(dictionary, client)


def test_the_old_answer_limit_is_not_kept(tmp_path) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text("llm: {max_tokens: 2048, model: qwen}", "utf-8")
    assert load_settings(path).llm.max_tokens == 4096
    assert load_settings(path).llm.model == "qwen"
