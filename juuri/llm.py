"""LLM backends. Each backend is any object with `complete(prompt) -> str`.

A backend may also have `complete_json(prompt, json_schema) -> str`, which
returns output constrained to a JSON Schema. Extraction uses it when present.
"""

import json
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """Raised when an LLM backend call fails."""


class OllamaLLM:
    """Calls a local Ollama server (https://ollama.com) over HTTP."""

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        if not model:
            raise ValueError("model is required")
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        """Return the model's reply to `prompt`, as JSON text."""
        return self._generate(prompt, "json")

    def complete_json(self, prompt: str, json_schema: dict) -> str:
        """Return a reply that Ollama constrains to `json_schema` (structured outputs, Ollama 0.5 or later).

        An older Ollama rejects the request, which raises LLMError. Pass
        constrained=False to ingest() to use complete() instead.
        """
        if not isinstance(json_schema, dict):
            raise ValueError("json_schema must be a dict")
        return self._generate(prompt, json_schema)

    def _generate(self, prompt: str, fmt) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": fmt,
                "options": {"temperature": 0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ollama request to {self.host} failed: {exc}") from exc
        if "response" not in payload:
            raise LLMError(f"Ollama returned no 'response' field: {payload.get('error', payload)}")
        return payload["response"]


class OllamaEmbedder:
    """Embeds text with a local Ollama embedding model, e.g. nomic-embed-text."""

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        if not model:
            raise ValueError("model is required")
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def embed(self, texts):
        """Return one vector (list of floats) per input text."""
        texts = list(texts)
        if not texts:
            return []
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/embed", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ollama embed request to {self.host} failed: {exc}") from exc
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise LLMError(f"Ollama returned unexpected embeddings: {payload.get('error', 'bad shape')}")
        return vectors
