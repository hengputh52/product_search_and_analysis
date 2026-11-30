"""Talk to a local LLM running in Ollama (https://ollama.com).

Ollama runs open-source models (downloaded from its library, many originally from
Hugging Face) on your GPU and serves them at http://127.0.0.1:11434.

Speed tricks used here:
  - streaming: the answer arrives word by word, so the user sees text after ~0.3 s
    instead of waiting for the whole answer;
  - keep_alive: the model stays in GPU memory between questions (loading it takes seconds);
  - num_predict / num_ctx: cap the answer length and the memory the model reserves.

Using another LLM later (a bigger model, or a hosted API)? Write a class with the same
`stream(messages)` method and pass it to ShopBot(llm=...). Nothing else changes.
"""
import json
from typing import Iterator

import httpx

from product_search_analysis.config import (
    LLM_CONTEXT_TOKENS,
    LLM_KEEP_ALIVE,
    LLM_MAX_ANSWER_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_URL,
)


class LLMError(RuntimeError):
    """The LLM could not be reached or returned an error."""


class OllamaLLM:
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
