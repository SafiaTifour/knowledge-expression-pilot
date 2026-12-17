"""Hosted OpenAI-compatible chat-completions backend."""

from __future__ import annotations

import copy
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


class ModelError(RuntimeError):
    """Raised when a model backend cannot generate a response."""


@dataclass
class GenerationResult:
    text: str
    latency_s: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelClient:
    def generate(self, messages: Sequence[dict[str, str]], max_tokens: int) -> GenerationResult:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError


def resolve_api_key(
    api_key: str | None = None,
    api_key_env: str | None = None,
    api_key_file: str | None = None,
) -> tuple[str, str]:
    """Resolve a credential without logging or returning it in metadata."""
    if api_key and api_key.strip():
        return api_key.strip(), "config:api_key"
    if api_key_env:
        value = os.environ.get(api_key_env)
        if value and value.strip():
            return value.strip(), f"env:{api_key_env}"
    if api_key_file:
        path = Path(api_key_file).expanduser()
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value, "file:api_key_file"
    raise ModelError(
        "No API key found. Set the configured environment variable or place the "
        "key in the configured key file."
    )


def redact_config(value: Any, key_name: str | None = None) -> Any:
    """Return a JSON-safe copy of config with credentials and home paths removed."""
    if key_name in {"api_key", "authorization", "Authorization"}:
        return "<redacted>"
    if key_name == "api_key_file" and isinstance(value, str):
        home = str(Path.home())
        if value.startswith(home):
            return "~" + value[len(home):]
        return "<configured-key-file>"
    if isinstance(value, dict):
        return {key: redact_config(item, key) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_config(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


class OpenAICompatibleClient(ModelClient):
    """Minimal OpenAI-compatible chat-completions client using the standard library."""

    def __init__(
        self,
        model_id: str,
        base_url: str,
        *,
        api_key: str | None = None,
        api_key_env: str | None = "PILOT_API_KEY",
        api_key_file: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = 20261217,
        request_timeout_s: float = 300.0,
        max_retries: int = 2,
        retry_backoff_s: float = 2.0,
        extra_body: dict[str, Any] | None = None,
        operator_model_note: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.seed = seed
        self.request_timeout_s = float(request_timeout_s)
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self.extra_body = copy.deepcopy(extra_body or {})
        self.operator_model_note = operator_model_note
        self._api_key, self._api_key_source = resolve_api_key(
            api_key, api_key_env, api_key_file
        )

    @property
    def chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _request(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        request = urllib.request.Request(
            self.chat_completions_url,
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.request_timeout_s) as response:
                response_headers = {key.lower(): value for key, value in response.headers.items()}
                return json.loads(response.read().decode("utf-8")), response_headers
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                detail = ""
            message = f"HTTP {error.code} from chat-completions endpoint"
            if detail:
                message += f": {detail}"
            raise ModelError(message) from error

    def generate(self, messages: Sequence[dict[str, str]], max_tokens: int) -> GenerationResult:
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [dict(message) for message in messages],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        for key, value in self.extra_body.items():
            body[key] = copy.deepcopy(value)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response, response_headers = self._request(body)
                latency_s = time.perf_counter() - started
                choices = response.get("choices") or []
                if not choices:
                    raise ModelError("chat-completions response contained no choices")
                message = choices[0].get("message") or {}
                content = message.get("content", "")
                if content is None:
                    content = ""
                if not isinstance(content, str):
                    content = str(content)
                metadata = {
                    "api_response": response,
                    "response_id": response.get("id"),
                    "response_model": response.get("model"),
                    "response_created": response.get("created"),
                    "finish_reason": choices[0].get("finish_reason"),
                    "usage": response.get("usage"),
                    "system_fingerprint": response.get("system_fingerprint"),
                    "request_id": response_headers.get("x-request-id"),
                    "reasoning_content_present": bool(message.get("reasoning_content")),
                    "http_attempts": attempt + 1,
                }
                return GenerationResult(text=content, latency_s=latency_s, metadata=metadata)
            except ModelError as error:
                last_error = error
                text = str(error)
                is_retryable = any(
                    marker in text
                    for marker in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
                )
                if not is_retryable or attempt >= self.max_retries:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
                last_error = error
                if attempt >= self.max_retries:
                    raise ModelError(
                        f"Request to chat-completions endpoint failed after "
                        f"{attempt + 1} attempt(s): {type(error).__name__}"
                    ) from error
            time.sleep(self.retry_backoff_s * (2 ** attempt))

        raise ModelError(f"Request failed: {last_error}")

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "openai_compatible",
            "model_id": self.model_id,
            "base_url": self.base_url,
            "chat_completions_url": self.chat_completions_url,
            "api_key_source": self._api_key_source,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "request_timeout_s": self.request_timeout_s,
            "max_retries": self.max_retries,
            "retry_backoff_s": self.retry_backoff_s,
            "extra_body": copy.deepcopy(self.extra_body),
            "operator_model_note": self.operator_model_note,
        }


def collect_environment() -> dict[str, Any]:
    """Collect non-secret runtime and hardware information."""
    environment: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    for module_name in ("numpy", "scipy", "pandas", "matplotlib", "yaml", "pytest"):
        try:
            module = __import__(module_name)
            environment[f"{module_name}_version"] = getattr(module, "__version__", "unknown")
        except Exception:
            environment[f"{module_name}_version"] = None
    return environment


def build_client(model_config: dict[str, Any]) -> ModelClient:
    """Instantiate the configured model backend."""
    backend = str(model_config.get("backend", "openai_compatible")).lower()
    if backend in {"openai", "openai_compatible", "vllm"}:
        return OpenAICompatibleClient(
            model_id=str(model_config["model_id"]),
            base_url=str(model_config["base_url"]),
            api_key=model_config.get("api_key"),
            api_key_env=model_config.get("api_key_env", "PILOT_API_KEY"),
            api_key_file=model_config.get("api_key_file"),
            temperature=float(model_config.get("temperature", 0.0)),
            top_p=float(model_config.get("top_p", 1.0)),
            seed=model_config.get("seed"),
            request_timeout_s=float(model_config.get("request_timeout_s", 300.0)),
            max_retries=int(model_config.get("max_retries", 2)),
            retry_backoff_s=float(model_config.get("retry_backoff_s", 2.0)),
            extra_body=model_config.get("extra_body"),
            operator_model_note=model_config.get("operator_model_note"),
        )
    raise ModelError(
        f"Unknown model backend '{backend}'; expected 'openai_compatible'"
    )
