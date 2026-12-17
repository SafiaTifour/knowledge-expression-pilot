from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.model import (
    OpenAICompatibleClient,
    build_client,
    redact_config,
    resolve_api_key,
)


class _Handler(BaseHTTPRequestHandler):
    captured: list[dict] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _Handler.captured.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": body,
            }
        )
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Canberra"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("x-request-id", "req-test")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):  # noqa: A003
        return


@pytest.fixture()
def mock_server():
    _Handler.captured = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_openai_compatible_client_sends_expected_request(mock_server):
    client = OpenAICompatibleClient(
        model_id="test-model",
        base_url=mock_server,
        api_key="dummy-not-a-real-key",
        temperature=0.0,
        top_p=1.0,
        seed=7,
        request_timeout_s=5,
        max_retries=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    messages = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is the capital of Australia?"},
    ]
    result = client.generate(messages, max_tokens=16)

    assert result.text == "Canberra"
    assert result.latency_s >= 0
    assert result.metadata["response_model"] == "test-model"
    assert result.metadata["response_id"] == "chatcmpl-test"
    assert result.metadata["finish_reason"] == "stop"
    assert result.metadata["request_id"] == "req-test"
    assert result.metadata["http_attempts"] == 1

    assert len(_Handler.captured) == 1
    captured = _Handler.captured[0]
    assert captured["path"] == "/v1/chat/completions"
    assert captured["authorization"] == "Bearer dummy-not-a-real-key"
    body = captured["body"]
    assert body["model"] == "test-model"
    assert body["messages"] == messages
    assert body["temperature"] == 0.0
    assert body["top_p"] == 1.0
    assert body["seed"] == 7
    assert body["max_tokens"] == 16
    assert body["stream"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_client_describe_and_redaction_do_not_expose_key(mock_server):
    client = OpenAICompatibleClient(
        model_id="test-model",
        base_url=mock_server,
        api_key="dummy-not-a-real-key",
    )
    description = json.dumps(client.describe())
    assert "dummy-not-a-real-key" not in description
    assert client.describe()["api_key_source"] == "config:api_key"

    redacted = redact_config(
        {
            "model": {
                "api_key": "dummy-not-a-real-key",
                "api_key_env": "PILOT_API_KEY",
                "api_key_file": "~/.informed_pcg_api_key",
            }
        }
    )
    assert redacted["model"]["api_key"] == "<redacted>"
    assert redacted["model"]["api_key_env"] == "PILOT_API_KEY"
    assert "informed_pcg" not in json.dumps(redacted)


def test_api_key_resolution_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("PILOT_TEST_KEY", raising=False)
    key_file = tmp_path / "key.txt"
    key_file.write_text("file-dummy-key\n", encoding="utf-8")

    value, source = resolve_api_key(api_key_env="PILOT_TEST_KEY", api_key_file=str(key_file))
    assert value == "file-dummy-key"
    assert source == "file:api_key_file"

    monkeypatch.setenv("PILOT_TEST_KEY", "env-dummy-key")
    value, source = resolve_api_key(api_key_env="PILOT_TEST_KEY", api_key_file=str(key_file))
    assert value == "env-dummy-key"
    assert source == "env:PILOT_TEST_KEY"

    value, source = resolve_api_key(api_key="direct-dummy-key")
    assert value == "direct-dummy-key"
    assert source == "config:api_key"


def test_build_client_rejects_unknown_backend():
    with pytest.raises(Exception, match="Unknown model backend"):
        build_client({"backend": "not-a-backend"})
