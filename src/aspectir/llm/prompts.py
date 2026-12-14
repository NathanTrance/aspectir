"""Prompt builders — canonical, versioned, JSON-only outputs.

The teacher NEVER sees review text for paraphrase tasks (constraints + lexicon
aliases only), and never sees qrels.
"""

from __future__ import annotations

import json
from typing import Any

from aspectir.errors import ConfigError
from aspectir.llm.base import TaskKind

PROMPT_VERSION = "v1"

_JSON_ONLY = (
    "You are a data-generation engine for a research pipeline. "
    "Respond with a single JSON object only. No markdown, no prose."
)


def build_messages(kind: TaskKind, payload: dict[str, Any]) -> list[dict[str, str]]:
    builder = {
        TaskKind.query_paraphrase: _paraphrase,
        TaskKind.counterfactual_negative: _counterfactual,
        TaskKind.query_parse: _parse,
        TaskKind.opinion_extract: _opinion,
    }[kind]
    return builder(payload)


def _paraphrase(p: dict[str, Any]) -> list[dict[str, str]]:
    constraints = p["constraints"]  # [{aspect, sentiment|null}]
    aliases = p.get("aliases", {})
    spec = {
        "task": ("Rewrite an aspect-sentiment information need into 2 natural "
                 "search queries. Preserve EXACTLY the given constraints in every "
                 "variant. aspect-only constraints must not acquire a sentiment."),
        "constraints": constraints,
        "aspect_aliases": aliases,
        "output_schema": {
            "variants": [
                {"text": "string", "declared_constraints": constraints, "variant_type": "paraphrase"}
            ]
        },
    }
    return [
        {"role": "system", "content": _JSON_ONLY},
        {"role": "user", "content": json.dumps(spec, ensure_ascii=False, sort_keys=True)},
    ]


def _counterfactual(p: dict[str, Any]) -> list[dict[str, str]]:
    spec = {
        "task": ("Minimally edit the review sentence to apply the requested change. "
                 "Keep everything else identical. Output JSON only."),
        "sentence": p["sentence"],
        "change": p["change"],  # {"type": "flip_polarity"|"substitute_aspect", ...}
        "output_schema": {
            "text": "string",
            "changed_fields": ["string"],
            "effective_constraints": [{"aspect": "string", "sentiment": "string|null"}],
        },
    }
    return [
        {"role": "system", "content": _JSON_ONLY},
        {"role": "user", "content": json.dumps(spec, ensure_ascii=False, sort_keys=True)},
    ]


def _parse(p: dict[str, Any]) -> list[dict[str, str]]:
    spec = {
        "task": ("Extract aspect-sentiment constraints from the query using ONLY the "
                 "provided ontology aspects. If none matches, return unknown=true."),
        "query": p["query"],
        "ontology_aspects": p["ontology_aspects"],
        "aliases": p.get("aliases", {}),
        "output_schema": {
            "constraints": [{"aspect": "string", "sentiment": "positive|negative|neutral|null"}],
            "unknown": "bool",
        },
    }
    return [
        {"role": "system", "content": _JSON_ONLY},
        {"role": "user", "content": json.dumps(spec, ensure_ascii=False, sort_keys=True)},
    ]


def _opinion(p: dict[str, Any]) -> list[dict[str, str]]:
    spec = {
        "task": ("List every aspect-sentiment opinion expressed in the sentence. "
                 "Evidence spans must be exact substrings of the input."),
        "sentence": p["sentence"],
        "ontology_aspects": p["ontology_aspects"],
        "output_schema": {
            "opinions": [
                {"aspect": "string", "sentiment": "positive|negative|neutral",
                 "evidence": "exact substring or null", "confidence": "0..1"}
            ],
            "no_opinions": "bool",
        },
    }
    return [
        {"role": "system", "content": _JSON_ONLY},
        {"role": "user", "content": json.dumps(spec, ensure_ascii=False, sort_keys=True)},
    ]


def parse_json_content(content: str) -> dict[str, Any]:
    """Parse JSON with at most one repair attempt (fenced/block extraction)."""
    text = content.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ConfigError(f"model returned non-JSON output: {content[:120]!r}")
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise ConfigError(f"unrepairable JSON output: {e}; head={text[:120]!r}") from e
    if not isinstance(obj, dict):
        raise ConfigError("model output JSON is not an object")
    return obj
