from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from research_agent.config import Settings


RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


class BaseLLMClient(ABC):
    provider: str
    model: str

    @abstractmethod
    def generate_synthesis(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return a JSON dict with 'conclusion', 'macro_and_supply_chain_context', and 'limitations'."""


class MockLLMClient(BaseLLMClient):
    """Deterministic, evidence-grounded offline LLM adapter for fast regression tests and zero-cost demos."""

    def __init__(self) -> None:
        self.provider = "mock"
        self.model = "deterministic-mock"

    def generate_synthesis(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        marker = "EVIDENCE_JSON:"
        if marker in user_prompt:
            raw = user_prompt.split(marker, 1)[1].strip()
            try:
                evidence = json.loads(raw)
                return {
                    "conclusion": evidence.get("deterministic_conclusion", "근거 데이터를 기반으로 요약했습니다."),
                    "macro_and_supply_chain_context": evidence.get("deterministic_context", ""),
                    "limitations": evidence.get("deterministic_limitations", []),
                }
            except json.JSONDecodeError:
                pass
        return {
            "conclusion": "제공된 근거 컨텍스트를 기반으로 응답을 생성했습니다.",
            "macro_and_supply_chain_context": "",
            "limitations": [],
        }


class OllamaLLMClient(BaseLLMClient):
    """Local Ollama adapter (e.g., llama3.1:latest) with JSON-mode output and bounded generation length."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1:latest",
        timeout_sec: float = 150.0,
        num_predict: int = 512,
    ):
        self.provider = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.num_predict = num_predict

    def generate_synthesis(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1, "num_predict": self.num_predict},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
        return json.loads(content)


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini API free-tier adapter with automatic RPM pacing and 429 retry backoff."""

    _last_request_ts: float = 0.0

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        min_interval_sec: float = 4.3,
        max_retries: int = 3,
    ):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        self.provider = "gemini"
        self.api_key = api_key
        self.model = model
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries

    def _pace(self) -> None:
        if self.min_interval_sec <= 0:
            return
        now = time.monotonic()
        elapsed = now - GeminiLLMClient._last_request_ts
        if GeminiLLMClient._last_request_ts > 0 and elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        GeminiLLMClient._last_request_ts = time.monotonic()

    def generate_synthesis(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                return json.loads(response.text)
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                if not is_rate_limit or attempt >= self.max_retries:
                    raise
                match = RETRY_DELAY_RE.search(err_str)
                wait_sec = min(float(match.group(1)) + 1.5, 65.0) if match else min(15.0 * (attempt + 1), 60.0)
                time.sleep(wait_sec)
                GeminiLLMClient._last_request_ts = time.monotonic()

        assert last_exc is not None
        raise last_exc


def create_llm_client(settings: Settings, provider_override: str | None = None) -> BaseLLMClient:
    provider = (provider_override or settings.llm_provider).strip().lower()
    if provider == "mock":
        return MockLLMClient()
    if provider == "ollama":
        return OllamaLLMClient(base_url=settings.ollama_base_url, model=settings.ollama_model)
    if provider == "gemini":
        return GeminiLLMClient(api_key=settings.gemini_api_key, model=settings.gemini_model)
    raise ValueError(f"Unsupported LLM provider: {provider}. Choose 'mock', 'ollama', or 'gemini'.")
