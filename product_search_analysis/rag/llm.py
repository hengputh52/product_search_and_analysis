"""LLM clients for RAG: local Ollama or OpenAI (using OPENAI_API_KEY / OPEN_AI_KEY in .env).

Two ways to run the LLM:
  1. OpenAI API (`OpenAILLM`): uses `OPENAI_API_KEY` (or `OPEN_AI_KEY`) from `.env`, no Ollama needed.
     Also works with any OpenAI-compatible endpoint via `OPENAI_BASE_URL`.
  2. Local Ollama (`OllamaLLM`): runs open-source models locally at http://127.0.0.1:11434.

`create_llm()` picks between them based on `LLM_PROVIDER` ("auto" | "openai" | "ollama"):
  - "auto" (default): uses OpenAI when an API key is set in `.env`, otherwise Ollama.
  - "openai" / "ollama": always uses that provider.

Both classes share the same `stream(messages)` interface, so ShopBot works identically with either.
"""
import json
import os
from typing import Iterator

import httpx

from product_search_analysis.config import (
    LLM_CONTEXT_TOKENS,
    LLM_KEEP_ALIVE,
    LLM_MAX_ANSWER_TOKENS,
    LLM_MODEL,
    LLM_REASONING_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_URL,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)


class LLMError(RuntimeError):
    """The LLM could not be reached or returned an error."""


def _env_openai_api_key() -> str:
    return (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("OPEN_AI_KEY")
        or os.getenv("open_ai_key")
        or ""
    ).strip()


def has_openai_api_key() -> bool:
    """True when OPENAI_API_KEY (or OPEN_AI_KEY) is configured in the environment / .env."""
    return bool(_env_openai_api_key())


def resolve_provider(provider: str | None = None, api_key: str | None = None) -> str:
    """Resolve 'auto' / 'openai' / 'ollama' to either 'openai' or 'ollama'."""
    raw = os.getenv("LLM_PROVIDER", "auto") if provider is None else provider
    chosen = raw.strip().lower() or "auto"
    if chosen == "auto":
        key = _env_openai_api_key() if api_key is None else api_key.strip()
        return "openai" if key else "ollama"
    if chosen in ("openai", "ollama"):
        return chosen
    raise ValueError(f"Unknown LLM provider {provider!r}. Expected 'auto', 'openai', or 'ollama'.")


class OllamaLLM:
    provider = "ollama"

    def __init__(self, model: str = LLM_MODEL, url: str = OLLAMA_URL, client: httpx.Client | None = None):
        self.model = model
        self.url = url.rstrip("/")
        # One client for all questions: it reuses the connection (tests pass a fake one).
        self.client = client or httpx.Client(timeout=LLM_TIMEOUT_SECONDS)

    def _payload(self, messages: list[dict], max_tokens: int) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": LLM_KEEP_ALIVE,
            "options": {
                "temperature": LLM_TEMPERATURE,
                "num_predict": max_tokens,
                "num_ctx": LLM_CONTEXT_TOKENS,
            },
        }

    def stream(self, messages: list[dict], max_tokens: int = LLM_MAX_ANSWER_TOKENS) -> Iterator[str]:
        """Yield the answer piece by piece as the model writes it."""
        try:
            with self.client.stream("POST", f"{self.url}/api/chat", json=self._payload(messages, max_tokens)) as r:
                if r.status_code != 200:
                    r.read()
                    raise LLMError(f"Ollama returned {r.status_code}: {r.text.strip()}"
                                   f"{self._hint(r.text)}")
                for line in r.iter_lines():         # Ollama sends one JSON object per line
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise LLMError(f"Ollama error: {data['error']}")
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                # Reading to the end (not stopping at "done") lets httpx reuse the connection
                # for the next question instead of opening a new one.
        except httpx.ConnectError as e:
            raise LLMError(f"Cannot reach Ollama at {self.url}. Is it running? "
                           "Start the Ollama app (or run `ollama serve`).") from e

    def _hint(self, error_text: str) -> str:
        if "not found" in error_text:
            return f"\nDownload the model first: ollama pull {self.model}"
        return ""

    def warm_up(self) -> None:
        """Load the model into GPU memory now, so the first real question is fast."""
        for _ in self.stream([{"role": "user", "content": "Hi"}], max_tokens=1):
            pass


def _extract_error_message(text: str) -> str:
    try:
        data = json.loads(text)
    except ValueError:
        return text.strip()
    error = data.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error).strip()
    if error:
        return str(error).strip()
    return text.strip()


def _model_basename(model: str) -> str:
    return model.rsplit("/", 1)[-1].strip().lower()


def _is_openai_strict_reasoning_model(model: str) -> bool:
    """OpenAI models that reject `max_tokens` and custom `temperature`."""
    return _model_basename(model).startswith(("o1", "o3", "o4", "gpt-5"))


def _is_reasoning_model(model: str) -> bool:
    """Models whose internal reasoning consumes `max_completion_tokens`."""
    return _is_openai_strict_reasoning_model(model) or _model_basename(model).startswith(
        ("gpt-oss", "deepseek-r1", "qwq")
    )


class OpenAILLM:
    """OpenAI Chat Completions streaming client using httpx (no extra SDK dependency)."""

    provider = "openai"

    def __init__(
        self,
        model: str = OPENAI_MODEL,
        api_key: str | None = None,
        base_url: str = OPENAI_BASE_URL,
        client: httpx.Client | None = None,
    ):
        self.model = model
        self.api_key = (_env_openai_api_key() if api_key is None else api_key).strip()
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=LLM_TIMEOUT_SECONDS)

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise LLMError(
                "OPENAI_API_KEY is missing. Add OPENAI_API_KEY (or OPEN_AI_KEY) to your .env file, "
                "or switch to Ollama (LLM_PROVIDER=ollama)."
            )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _effective_max_tokens(self, max_tokens: int | None) -> int:
        if max_tokens is not None:
            return max_tokens
        return LLM_REASONING_MAX_TOKENS if _is_reasoning_model(self.model) else LLM_MAX_ANSWER_TOKENS

    def _payload(self, messages: list[dict], max_tokens: int | None) -> dict:
        limit = self._effective_max_tokens(max_tokens)
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }
        # Reasoning models use `max_completion_tokens`; OpenAI's o1/o3/o4/gpt-5 also reject custom `temperature`.
        if _is_reasoning_model(self.model):
            payload["max_completion_tokens"] = limit
            if not _is_openai_strict_reasoning_model(self.model):
                payload["temperature"] = LLM_TEMPERATURE
            if _model_basename(self.model).startswith("gpt-oss"):
                payload["reasoning_effort"] = "low"
        else:
            payload["max_tokens"] = limit
            payload["temperature"] = LLM_TEMPERATURE
        return payload

    def stream(self, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]:
        """Yield the answer piece by piece from OpenAI's streaming chat completions endpoint."""
        self._require_api_key()
        payload = self._payload(messages, max_tokens)
        yielded = False
        saw_reasoning = False
        finish_reason = None
        try:
            with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as r:
                if r.status_code != 200:
                    r.read()
                    detail = _extract_error_message(r.text)
                    raise LLMError(f"OpenAI returned {r.status_code}: {detail}{self._hint(r.status_code)}")
                for line in r.iter_lines():         # SSE: `data: {...}` and `data: [DONE]`
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    data = json.loads(raw)
                    if data.get("error"):
                        err = data["error"]
                        msg = err.get("message", err) if isinstance(err, dict) else err
                        raise LLMError(f"OpenAI error: {msg}")
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning") or delta.get("reasoning_content"):
                        saw_reasoning = True
                    piece = delta.get("content") or ""
                    if piece:
                        yielded = True
                        yield piece
        except httpx.ConnectError as e:
            raise LLMError(
                f"Cannot reach OpenAI API at {self.base_url}. "
                "Check your internet connection or OPENAI_BASE_URL."
            ) from e
        except httpx.TimeoutException as e:
            raise LLMError(f"Timed out waiting for OpenAI API at {self.base_url}.") from e

        if not yielded and saw_reasoning and finish_reason == "length":
            limit = payload.get("max_completion_tokens") or payload.get("max_tokens")
            raise LLMError(
                f"Model '{self.model}' spent all {limit} completion tokens on internal reasoning "
                "before writing an answer. Increase LLM_REASONING_MAX_TOKENS in config.py or use a non-reasoning model."
            )

    def _hint(self, status_code: int) -> str:
        if status_code == 401:
            return "\nCheck OPENAI_API_KEY (or OPEN_AI_KEY) in your .env file."
        if status_code == 404:
            return f"\nCheck OPENAI_MODEL (currently '{self.model}') or OPENAI_BASE_URL in your .env file."
        if status_code == 429:
            return "\nOpenAI rate limit or quota exceeded; check your OpenAI billing/usage."
        return ""

    def warm_up(self) -> None:
        """Validate configuration without sending a paid request to OpenAI."""
        self._require_api_key()


def create_llm(
    provider: str | None = None,
    model: str | None = None,
    *,
    api_key: str | None = None,
    url: str | None = None,
    base_url: str | None = None,
    client: httpx.Client | None = None,
) -> OllamaLLM | OpenAILLM:
    """Create either OpenAILLM or OllamaLLM based on `provider` / `.env`."""
    chosen = resolve_provider(provider, api_key=api_key)
    if chosen == "openai":
        return OpenAILLM(
            model=model or OPENAI_MODEL,
            api_key=api_key,
            base_url=base_url or OPENAI_BASE_URL,
            client=client,
        )
    return OllamaLLM(
        model=model or LLM_MODEL,
        url=url or OLLAMA_URL,
        client=client,
    )
