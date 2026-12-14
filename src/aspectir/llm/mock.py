"""Deterministic mock provider — fixtures/plumbing ONLY.

Every response is tagged ``provider: "mock"``; downstream export refuses
mock-tagged data in non-fixture bundles.
"""

from __future__ import annotations

import json
from typing import Any

from aspectir.llm.base import LLMResponse, TaskKind, Usage
from aspectir.llm.prompts import build_messages


def _user_payload(messages: list[dict[str, str]]) -> dict[str, Any]:
    return json.loads(messages[-1]["content"])


class MockProvider:
    name = "mock"

    def complete(self, messages: list[dict[str, str]], *, params: dict[str, Any],
                 response_format_json: bool) -> LLMResponse:
        kind = TaskKind(params["task_kind"]) if "task_kind" in params else self._infer(messages)
        spec = _user_payload(messages)
        if kind is TaskKind.query_paraphrase:
            cs = spec["constraints"]
            body = {
                "variants": [],
                "provider": "mock",
            }
            for i, template in enumerate(("variants",)):
                pass  # placeholder to keep symmetry
            body["variants"] = _paraphrases(cs, spec.get("aspect_aliases", {}))
            content = json.dumps(body, sort_keys=True)
        elif kind is TaskKind.query_parse:
            body = {"constraints": spec["query"].get("constraints", []) if isinstance(spec["query"], dict) else [],
                    "unknown": False, "provider": "mock"}
            content = json.dumps(body, sort_keys=True)
        elif kind is TaskKind.counterfactual_negative:
            body = {"text": spec["sentence"].upper() + " (mock)",
                    "changed_fields": [spec["change"]["type"]], "effective_constraints": [],
                    "provider": "mock"}
            content = json.dumps(body, sort_keys=True)
        else:
            body = {"opinions": [], "no_opinions": True, "provider": "mock"}
            content = json.dumps(body, sort_keys=True)
        return LLMResponse(content=content, usage=Usage(input_tokens=10, output_tokens=10),
                           provider_meta={"provider": "mock"})

    def _infer(self, messages: list[dict[str, str]]) -> TaskKind:
        spec = _user_payload(messages)
        if "constraints" in spec and "aspect_aliases" in spec:
            return TaskKind.query_paraphrase
        if "sentence" in spec and "change" in spec:
            return TaskKind.counterfactual_negative
        if "query" in spec:
            return TaskKind.query_parse
        return TaskKind.opinion_extract


def _paraphrases(constraints: list[dict[str, Any]], aliases: dict[str, list[str]]) -> list[dict[str, Any]]:
    def clause(c: dict[str, Any]) -> str:
        if c.get("sentiment") is None:
            return f"anything about {c['aspect']}"
        return f"{c['sentiment']} {c['aspect']}"

    clauses = " and ".join(clause(c) for c in constraints)
    return [
        {"text": f"I'm looking for reviews mentioning {clauses}.",
         "declared_constraints": constraints, "variant_type": "paraphrase"},
        {"text": f"Show me sentences with {clauses}.",
         "declared_constraints": constraints, "variant_type": "paraphrase"},
    ]
