"""Model backends: hosted OpenAI-compatible endpoint and local Hugging Face."""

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


class HuggingFaceClient(ModelClient):
    """Local Hugging Face causal-LM backend with deterministic greedy decoding."""

    def __init__(
        self,
        model_id: str,
        *,
        dtype: str = "float32",
        device: str = "cpu",
        num_threads: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.dtype_name = dtype
        self.device_requested = device
        self.num_threads = num_threads
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self._tokenizer = None
        self._model = None
        self._device = None
        self._dtype = None
        self._load_seconds: float | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        # Avoid optional TensorFlow imports in environments where Transformers'
        # TF bridge is installed but its native DLL cannot load.
        os.environ.setdefault("USE_TF", "0")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise ModelError(
                "Hugging Face backend requires 'torch' and 'transformers'. "
                "Install requirements.txt or use the openai_compatible backend."
            ) from error

        if self.num_threads:
            torch.set_num_threads(int(self.num_threads))

        device = self.device_requested
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ModelError(f"Requested device '{device}' but CUDA is not available")

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if self.dtype_name not in dtype_map:
            raise ModelError(
                f"Unsupported dtype '{self.dtype_name}'; expected one of {sorted(dtype_map)}"
            )
        dtype = dtype_map[self.dtype_name]

        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype)
        model.to(device)
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        self._dtype = dtype
        self._load_seconds = time.perf_counter() - started

    def _render_prompt(self, messages: Sequence[dict[str, str]]) -> str:
        assert self._tokenizer is not None
        if getattr(self._tokenizer, "chat_template", None):
            try:
                return self._tokenizer.apply_chat_template(
                    [dict(message) for message in messages],
                    tokenize=False,
                    add_generation_prompt=True,
                    **self.chat_template_kwargs,
                )
            except TypeError:
                return self._tokenizer.apply_chat_template(
                    [dict(message) for message in messages],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        parts = []
        for message in messages:
            parts.append(f"{message['role'].capitalize()}: {message['content']}")
        parts.append("Assistant:")
        return "\n".join(parts)

    def generate(self, messages: Sequence[dict[str, str]], max_tokens: int) -> GenerationResult:
        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None and self._model is not None and self._device is not None
        prompt = self._render_prompt(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])
        started = time.perf_counter()
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=int(max_tokens),
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        latency_s = time.perf_counter() - started
        new_tokens = output[0][prompt_tokens:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        terminated_with_eos = bool(
            new_tokens.numel() > 0
            and int(new_tokens[-1]) == int(self._tokenizer.eos_token_id)
        )
        return GenerationResult(
            text=text,
            latency_s=latency_s,
            metadata={
                "backend": "huggingface",
                "hf_model_id": self.model_id,
                "device": self._device,
                "dtype": str(self._dtype),
                "load_seconds": self._load_seconds,
                "prompt_tokens": prompt_tokens,
                "new_tokens": int(new_tokens.numel()),
                "finish_reason": "stop" if terminated_with_eos else "length",
                "do_sample": False,
                "transformers_version": __import__("transformers").__version__,
                "torch_version": torch.__version__,
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "huggingface",
            "hf_model_id": self.model_id,
            "device_requested": self.device_requested,
            "dtype": self.dtype_name,
            "num_threads": self.num_threads,
            "do_sample": False,
            "chat_template_kwargs": self.chat_template_kwargs,
            "load_seconds": self._load_seconds,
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
    try:
        import torch

        environment["torch_version"] = torch.__version__
        environment["cuda_available"] = bool(torch.cuda.is_available())
        environment["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        environment["cuda_devices"] = (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        )
    except Exception:
        environment["torch_version"] = None
        environment["cuda_available"] = False
        environment["cuda_device_count"] = 0
        environment["cuda_devices"] = []
    try:
        import transformers

        environment["transformers_version"] = transformers.__version__
    except Exception:
        environment["transformers_version"] = None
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
    if backend in {"huggingface", "hf", "local"}:
        return HuggingFaceClient(
            model_id=str(model_config.get("hf_model_id") or model_config.get("model_id")),
            dtype=str(model_config.get("hf_dtype", "float32")),
            device=str(model_config.get("hf_device", "cpu")),
            num_threads=model_config.get("hf_num_threads"),
            chat_template_kwargs=model_config.get("hf_chat_template_kwargs"),
        )
    raise ModelError(
        f"Unknown model backend '{backend}'; expected 'openai_compatible' or 'huggingface'"
    )
