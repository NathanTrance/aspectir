"""Core typed schemas (pydantic v2). See PROJECT_SPEC.md §5 for the contract.

Null means *unavailable*, never *implicit*. Unknown flags are explicit booleans.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Split = Literal["train", "dev", "test"]
Polarity = Literal["positive", "negative", "neutral"]

NegativeType = Literal[
    "polarity_reversal",
    "partial_satisfaction",
    "aspect_substitution",
    "annotation_missing",
    "topical",
]

NegativeSource = Literal["real", "synthetic"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Document(StrictModel):
    doc_id: str
    dataset: str
    domain: str
    split: Split
    text: str
    source_group: str
    synthetic: bool = False

    @field_validator("text")
    @classmethod
    def _text_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("document text must be non-empty")
        return v

    @field_validator("doc_id", "dataset", "domain", "source_group")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v:
            raise ValueError("identifier fields must be non-empty")
        return v


class RawSpan(StrictModel):
    term: str
    polarity: Polarity
    start: Optional[int] = None
    end: Optional[int] = None


class Opinion(StrictModel):
    aspect: Optional[str] = None  # canonical aspect; None = unmapped category
    category_raw: str
    sentiment: Polarity
    aspect_span: Optional[str] = None
    opinion_span: Optional[str] = None
    implicit_aspect: Optional[bool] = None
    implicit_opinion: Optional[bool] = None


class DocAnnotations(StrictModel):
    doc_id: str
    opinions: list[Opinion] = Field(default_factory=list)
    raw_terms: list[RawSpan] = Field(default_factory=list)
    ambiguous: bool = False  # same aspect with genuinely conflicting polarities

    def polarities_for(self, aspect: str) -> set[str]:
        return {
            o.sentiment for o in self.opinions if o.aspect == aspect and o.sentiment
        }

    def aspects(self) -> set[str]:
        return {o.aspect for o in self.opinions if o.aspect}

    @model_validator(mode="after")
    def _compute_ambiguous(self) -> "DocAnnotations":
        pols: dict[str, set[str]] = {}
        for o in self.opinions:
            if o.aspect:
                pols.setdefault(o.aspect, set()).add(o.sentiment)
        if any({"positive", "negative"} <= p for p in pols.values()):
            # write __dict__ directly: validate_assignment would re-run this validator
            self.__dict__["ambiguous"] = True
        return self


class Constraint(StrictModel):
    aspect: str
    sentiment: Optional[Polarity] = None  # None = aspect-only constraint


class Query(StrictModel):
    query_id: str
    need_id: str
    dataset: str
    split: Split
    text: str
    constraints: list[Constraint]
    operator: Literal["AND"] = "AND"
    type: Literal[
        "aspect_only",
        "single_aspect_polarity",
        "two_aspect_same",
        "two_aspect_conflict",
    ]
    variant: str
    provenance: str

    @field_validator("constraints")
    @classmethod
    def _constraints_nonempty(cls, v: list[Constraint]) -> list[Constraint]:
        if not v:
            raise ValueError("query requires at least one constraint")
        if len({c.aspect for c in v}) != len(v):
            raise ValueError("same-aspect conflicting constraints are excluded from core queries")
        return v


class Qrel(StrictModel):
    query_id: str
    doc_id: str
    relevance: int = Field(ge=0, le=3)


class Negative(StrictModel):
    doc_id: str
    type: NegativeType
    source: NegativeSource = "real"
    reason: Optional[str] = None


class TrainingGroup(StrictModel):
    query_id: str
    positive_doc_id: str
    negatives: list[Negative] = Field(default_factory=list)


class SyntheticDoc(StrictModel):
    doc_id: str
    parent_doc_id: str
    dataset: str
    domain: str
    split: Split = "train"
    text: str
    generator_model: str
    generator_revision: Optional[str] = None
    prompt_version: str
    prompt_hash: str
    verification: Literal["pending", "validated", "rejected"] = "pending"


class DatasetStats(StrictModel):
    dataset: str
    split: str
    documents: int = 0
    annotated_documents: int = 0
    queries: int = 0
    needs: int = 0
    qrel_pairs: int = 0
    notes: list[str] = Field(default_factory=list)
