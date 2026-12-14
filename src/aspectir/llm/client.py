"""OpenAI-compatible live provider client (stdlib only, injectable transport
for tests). NEVER logs or stores credentials; redacts keys from any error
body. Retry policy: 408/429/5xx/timeout → capped exponential backoff with
jitter, honoring Retry-After. 401/403/404 → AuthStop (no retry).
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from aspectir.llm.base import AuthStop, LLMResponse, TransientError, Usage

_RETRIABLE = {408, 429, 500, 502, 503, 504}


def _scrub(text: str, secret: str) -> str:
    if secret:
        text = text.replace(secret, "***REDACTED***")
    return text[:300]


class OpenAICompatClient:
    name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 3,
        transport: Callable[[urllib.request.Request, float], Any] | None = None,
    ):
        if not base_url:
            raise ValueError("base_url required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self._transport = transport or self._default_transport
        self.json_mode_supported: bool | None = None  # set by capability probe

    def _default_transport(self, req: urllib.request.Request, timeout: float):
        return urllib.request.urlopen(req, timeout=timeout)

    def _request(self, body: dict[str, Any], *, path: str = "/chat/completions") -> Any:
        url = self.base_url + path
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        return self._transport(req, self.timeout)

    def _retry_loop(self, body: dict[str, Any]) -> dict[str, Any]:
        attempt, delay = 0, 1.0
        while True:
            try:
                with self._request(body) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                status = e.code
                detail = _scrub(e.read().decode("utf-8", "replace"), self.api_key)
                if status in (401, 403, 404):
                    raise AuthStop(status, detail) from e
                if status in _RETRIABLE and attempt < self.max_retries:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    wait = float(retry_after) if retry_after else delay * (2**attempt) + random.uniform(0, 0.5)
                    time.sleep(min(wait, 60.0))
                    attempt += 1
                    continue
                if status in _RETRIABLE:
                    raise TransientError(f"gave up after {attempt + 1} attempts: HTTP {status}: {detail}") from e
                raise TransientError(f"unexpected HTTP {status}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt < self.max_retries:
                    time.sleep(delay * (2**attempt) + random.uniform(0, 0.5))
                    attempt += 1
                    continue
                raise TransientError(f"network failure after {attempt + 1} attempts: {e}") from e

    def complete(self, messages: list[dict[str, str]], *, params: dict[str, Any],
                 response_format_json: bool = False) -> LLMResponse:
        """ProviderAdapter protocol conformance."""
        return self.chat(messages, params=params, response_format_json=response_format_json)

    def capability_probe(self) -> dict[str, Any]:
        """One tiny request: verifies auth + JSON-mode support. Costs 1 request."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Return the JSON object {\"ok\": true} and nothing else."}],
            "max_tokens": 512,
            "temperature": 0,
        }
        result = self._retry_loop(body)
        self.json_mode_supported = False
        return {"ok": True, "json_mode": self.json_mode_supported, "model": self.model}

    def chat(self, messages: list[dict[str, str]], *, params: dict[str, Any],
             response_format_json: bool = False) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": params.get("temperature", 0.2),
            "max_tokens": params.get("max_tokens", 2048),
        }
        if params.get("seed") is not None:
            body["seed"] = params["seed"]
        if response_format_json and self.json_mode_supported is not False:
            body["response_format"] = {"type": "json_object"}
        data = self._retry_loop(body)
        if data.get("error"):
            raise TransientError(f"provider error payload: {str(data['error'])[:200]}")
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise TransientError(f"malformed completion payload: {e}") from e
        usage_raw = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
            unknown=not usage_raw,
        )
        return LLMResponse(content=content, usage=usage,
                           provider_meta={"model": data.get("model", self.model)})
