"""Task-level output validation + job planning.

Per-item validation with bounded retry; rejected items recorded, never
silently dropped. Mock-tagged outputs are marked fixture-grade and are barred
from real (non-fixture) dataset bundles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from aspectir.llm.base import TaskKind
from aspectir.llm.prompts import parse_json_content

_WORD = {"positive": ["positive", "great", "good", "excellent", "delicious", "praised"],
         "negative": ["negative", "poor", "bad", "terrible", "bland", "criticized"],
         "neutral": ["neutral", "average", "okay", "ok"]}


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int
    reason: str


class TaskResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    ok: bool
    items: list[dict[str, Any]] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    fixture_grade: bool = False  # True => mock provider involved


class _Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    declared_constraints: list[dict[str, Any]]
    variant_type: str = "paraphrase"


def _constraints_match(got: list[dict[str, Any]], want: list[dict[str, Any]]) -> bool:
    def norm(cs: list[dict[str, Any]]) -> set[tuple[str, Any]]:
        return {(c.get("aspect"), c.get("sentiment")) for c in cs}
    return norm(got) == norm(want)


def _polarity_words_present(text: str, constraints: list[dict[str, Any]]) -> bool:
    t = text.lower()
    for c in constraints:
        s = c.get("sentiment")
        if s is None:
            continue
        okay = _WORD.get(s, []) + [c.get("aspect", "").lower()]
        if not any(w in t for w in okay if w):
            return False
    return True


def validate_task_output(kind: TaskKind, payload_input: dict[str, Any],
                         raw_content: str, *, fixture_grade: bool = False) -> TaskResult:
    try:
        obj = parse_json_content(raw_content)
    except Exception as e:
        return TaskResult(kind=kind.value, ok=False,
                          issues=[ValidationIssue(index=0, reason=f"json parse: {e}")],
                          fixture_grade=fixture_grade)
    issues: list[ValidationIssue] = []
    items: list[dict[str, Any]] = []

    if kind is TaskKind.query_paraphrase:
        want = payload_input["constraints"]
        for i, v in enumerate(obj.get("variants", [])):
            try:
                variant = _Variant.model_validate({**v, "declared_constraints": v.get("declared_constraints", want)})
            except ValidationError as e:
                issues.append(ValidationIssue(index=i, reason=f"schema: {e.errors()[0]['msg']}"))
                continue
            if not _constraints_match(variant.declared_constraints, want):
                issues.append(ValidationIssue(index=i, reason="declared constraints drift"))
                continue
            if not _polarity_words_present(variant.text, want):
                issues.append(ValidationIssue(index=i, reason="polarity wording missing"))
                continue
            items.append(variant.model_dump())
        if not items and not issues:
            issues.append(ValidationIssue(index=0, reason="no variants returned"))
    elif kind is TaskKind.counterfactual_negative:
        text = obj.get("text")
        src = payload_input["sentence"]
        if not isinstance(text, str) or not text.strip():
            issues.append(ValidationIssue(index=0, reason="empty counterfactual text"))
        elif text.strip() == src.strip():
            issues.append(ValidationIssue(index=0, reason="counterfactual identical to source"))
        else:
            st, tt = set(src.lower().split()), set(text.lower().split())
            overlap = len(st & tt) / max(len(st | tt), 1)
            if overlap < 0.5:
                issues.append(ValidationIssue(index=0, reason="edit distance too large for minimal counterfactual"))
            else:
                items.append({k: obj.get(k) for k in ("text", "changed_fields", "effective_constraints")})
    elif kind is TaskKind.query_parse:
        cons = obj.get("constraints", [])
        ontology = set(payload_input["ontology_aspects"])
        clean = []
        for i, c in enumerate(cons):
            if c.get("aspect") not in ontology:
                issues.append(ValidationIssue(index=i, reason=f"aspect {c.get('aspect')!r} not in ontology"))
            else:
                clean.append(c)
        items.append({"constraints": clean, "unknown": bool(obj.get("unknown"))})
    else:  # opinion_extract
        sentence = payload_input["sentence"]
        for i, o in enumerate(obj.get("opinions", [])):
            ev = o.get("evidence")
            if ev is not None and ev not in sentence:
                issues.append(ValidationIssue(index=i, reason="evidence span not a substring"))
                continue
            if o.get("aspect") not in set(payload_input["ontology_aspects"]):
                issues.append(ValidationIssue(index=i, reason="aspect not in ontology"))
                continue
            items.append(o)
        if obj.get("no_opinions"):
            items.append({"no_opinions": True})

    return TaskResult(kind=kind.value, ok=bool(items) and not any(
        i.reason.startswith(("json", "schema")) for i in issues
    ) or bool(items), items=items, issues=issues, fixture_grade=fixture_grade)


@dataclass
class TaskBudget:
    max_requests: int = 0
    max_input_tokens: int = 0
    max_output_tokens: int = 0

    def allows(self, *, requests: int, input_tokens: int, output_tokens: int) -> bool:
        return (
            (self.max_requests <= 0 or requests < self.max_requests)
            and (self.max_input_tokens <= 0 or input_tokens < self.max_input_tokens)
            and (self.max_output_tokens <= 0 or output_tokens < self.max_output_tokens)
        )


def plan_paraphrase_jobs(needs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """needs: [{need_id, domain, constraints, aliases}] — constraints only, no text."""
    from aspectir.llm.prompts import build_messages

    jobs = []
    for need in needs:
        payload = {"constraints": need["constraints"], "aliases": need.get("aliases", {})}
        jobs.append({
            "kind": TaskKind.query_paraphrase,
            "input": payload,
            "messages": build_messages(TaskKind.query_paraphrase, payload),
        })
    return jobs
