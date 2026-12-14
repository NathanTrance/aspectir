"""Adapter protocol + shared registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from aspectir.schemas import DocAnnotations, Document, Split


@dataclass
class IngestResult:
    dataset: str
    domain: str
    split: Split
    corpus: list[Document] = field(default_factory=list)
    annotations: list[DocAnnotations] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_revision: str | None = None

    def extend_warning(self, msg: str) -> None:
        self.warnings.append(msg)


class CorpusAdapter(Protocol):
    dataset: str
    domain: str

    def ingest(self, path: str | Path) -> IngestResult:
        ...


def split_from_name(name: str) -> Split:
    s = name.strip().lower()
    if s not in ("train", "dev", "test", "val", "valid", "validation"):
        raise ValueError(f"unknown split name: {name!r}")
    return "dev" if s in ("dev", "val", "valid", "validation") else s  # type: ignore[return-value]
