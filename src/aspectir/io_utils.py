"""I/O helpers: JSONL/TSV, canonical JSON, SHA-256, atomic writes, TREC files."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

_CHUNK = 1 << 20


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(_CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing and on-disk payloads."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Write UTF-8 JSONL atomically. Returns number of records written."""
    count = 0
    tmp_lines: list[str] = []
    for rec in records:
        tmp_lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=False))
        count += 1
    atomic_write_text(path, "\n".join(tmp_lines) + ("\n" if tmp_lines else ""))
    return count


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:  # pragma: no cover - defensive
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e


def write_qrels_tsv(path: str | Path, qrels: Iterable[tuple[str, str, int]]) -> int:
    """TREC qrels: `qid 0 docid rel`, headerless."""
    rows = []
    for qid, did, rel in sorted(qrels):
        rows.append(f"{qid}\t0\t{did}\t{int(rel)}")
    atomic_write_text(path, "\n".join(rows) + ("\n" if rows else ""))
    return len(rows)


def read_qrels_tsv(path: str | Path) -> list[tuple[str, str, int]]:
    """Parse qrels with 3 or 4 columns (qid [iter] docid rel)."""
    out: list[tuple[str, str, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) == 4:
                qid, _iter, did, rel = parts
            elif len(parts) == 3:
                qid, did, rel = parts
            else:
                raise ValueError(f"{path}:{line_no}: expected 3 or 4 columns, got {len(parts)}")
            out.append((qid, did, int(rel)))
    return out


def write_trec_run(path: str | Path, run: dict[str, Sequence[tuple[str, float]]], tag: str = "aspectir") -> int:
    """TREC runfile with deterministic ranking (ties broken upstream by doc_id)."""
    lines: list[str] = []
    for qid in sorted(run):
        for rank, (doc_id, score) in enumerate(run[qid], start=1):
            lines.append(f"{qid}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{tag}")
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def read_trec_run(path: str | Path) -> dict[str, list[tuple[str, float]]]:
    run: dict[str, list[tuple[str, float]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            qid, _q0, doc_id, _rank, score, *_tag = parts
            run.setdefault(qid, []).append((doc_id, float(score)))
    return run


def du(path: str | Path) -> int:
    return Path(path).stat().st_size if Path(path).is_file() else sum(
        f.stat().st_size for f in Path(path).rglob("*") if f.is_file()
    )
