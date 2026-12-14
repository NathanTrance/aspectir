"""Versioned, self-contained dataset bundles — the ONLY artifact bridge
between machine A (API-assisted preparation) and machine B (offline GPU).

Export: collects prepared per-dataset split outputs into one tar.gz with a
manifest carrying SHA-256 for every file, counts, schema versions, sanitized
provenance and stats. Import verifies: archive safety (no absolute paths, no
`..`, no symlinks/hardlinks/devices), checksums, schema compatibility, ID
integrity, qrel coverage, split purity and train/test leakage. Credentials,
endpoint URLs and prompt *text* never enter bundles.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from aspectir import __version__
from aspectir.errors import FailedError, SecurityError
from aspectir.io_utils import canonical_json, now_iso, sha256_file, write_jsonl

BUNDLE_SCHEMA_VERSION = "1.0"
MANIFEST_NAME = "manifest.json"


@dataclass
class BundleFiles:
    """name → absolute source path (or inline JSON payload via `inline:`)."""

    entries: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def _member(name: str) -> str:
        # Tar member names always use "/"; a Windows-built name must match them.
        return name.replace("\\", "/")

    def add_path(self, name: str, path: str | Path) -> "BundleFiles":
        self.entries[self._member(name)] = str(path)
        return self

    def add_json(self, name: str, payload: Any) -> "BundleFiles":
        self.entries[self._member(name)] = "inline:" + canonical_json(payload)
        return self

    def add_text(self, name: str, text: str) -> "BundleFiles":
        """Raw (non-JSON-encoded) content — use for TSV/TREC files."""
        self.entries[self._member(name)] = "text:" + text
        return self


def build_manifest(
    files: BundleFiles,
    *,
    version: str,
    stats: dict[str, Any] | None = None,
    validation_report: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    fixture: bool = False,
) -> dict[str, Any]:
    file_records: list[dict[str, Any]] = []
    for name in sorted(files.entries):
        src = files.entries[name]
        if src.startswith(("inline:", "text:")):
            prefix = "inline:" if src.startswith("inline:") else "text:"
            body = src[len(prefix):].encode("utf-8")
            file_records.append({
                "name": name, "bytes": len(body),
                "sha256": _sha256_bytes(body), "inline": True,
            })
        else:
            file_records.append({
                "name": name, "bytes": Path(src).stat().st_size,
                "sha256": sha256_file(src), "inline": False,
            })
    manifest = {
        "bundle_version": version,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created": now_iso(),
        "generator": {"aspectir_version": __version__},
        "fixture": fixture,
        "files": file_records,
        "stats": stats or {},
        "validation_report": validation_report or {},
        "provenance": _sanitize_provenance(provenance or {}),
    }
    return manifest


def _sanitize_provenance(p: dict[str, Any]) -> dict[str, Any]:
    banned = ("api_key", "key", "authorization", "endpoint", "base_url", "prompt_text")
    def clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: ("***removed***" if any(b in k.lower() for b in banned) else clean(v))
                    for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(x) for x in obj]
        return obj
    return clean(p)


def _sha256_bytes(body: bytes) -> str:
    import hashlib

    return hashlib.sha256(body).hexdigest()


def export_bundle(out_path: str | Path, manifest: dict[str, Any], files: BundleFiles,
                  *, allow_fixture: bool = False) -> Path:
    if manifest.get("fixture") and not allow_fixture:
        raise SecurityError("fixture-grade data refused in real bundle export (pass allow_fixture=True for tests)")
    if any("mock" in json.dumps(f).lower() for f in manifest.get("provenance", {}).values()) and not allow_fixture:
        raise SecurityError("mock-provider outputs are barred from real bundles")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_body = canonical_json(manifest).encode("utf-8")

    with tarfile.open(out_path, "w:gz") as tar:
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size = len(manifest_body)
        info.mtime = 0
        tar.addfile(info, io.BytesIO(manifest_body))
        for name in sorted(files.entries):
            src = files.entries[name]
            if src.startswith(("inline:", "text:")):
                prefix = "inline:" if src.startswith("inline:") else "text:"
                body = src[len(prefix):].encode("utf-8")
                info = tarfile.TarInfo(name)
                info.size = len(body)
                info.mtime = 0
                tar.addfile(info, io.BytesIO(body))
            else:
                tar.add(src, arcname=name)
    return out_path


@dataclass
class ImportReport:
    manifest: dict[str, Any]
    extracted: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"extracted": self.extracted, "checks": self.checks,
                "bundle_version": self.manifest.get("bundle_version")}


def _safe_member(member: tarfile.TarInfo) -> PurePosixPath:
    if member.issym() or member.islnk():
        raise SecurityError(f"symlink/hardlink in bundle: {member.name}")
    if member.isdev():
        raise SecurityError(f"device file in bundle: {member.name}")
    p = PurePosixPath(member.name)
    if p.is_absolute() or ".." in p.parts or any(part.startswith("/") for part in p.parts):
        raise SecurityError(f"unsafe path in bundle: {member.name}")
    return p


def import_bundle(path: str | Path, dest: str | Path, *, expect_fixture: bool = False) -> ImportReport:
    path = Path(path)
    dest = Path(dest)
    with tarfile.open(path, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers()}
        if MANIFEST_NAME not in members:
            raise FailedError("bundle missing manifest.json")
        manifest = json.loads(tar.extractfile(MANIFEST_NAME).read().decode("utf-8"))  # type: ignore[union-attr]

        schema = manifest.get("schema_version", "0")
        if schema.split(".")[0] != BUNDLE_SCHEMA_VERSION.split(".")[0]:
            raise FailedError(f"incompatible bundle schema {schema} (expected {BUNDLE_SCHEMA_VERSION})")

        checks: dict[str, Any] = {}
        # 1. security + checksum
        declared = {f["name"]: f for f in manifest["files"]}
        extracted: list[str] = []
        for name, member in members.items():
            if name == MANIFEST_NAME:
                continue
            _safe_member(member)
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            data = src.read()
            target.write_bytes(data)
            actual = _sha256_bytes(data)
            rec = declared.get(name)
            if rec is None:
                raise FailedError(f"undeclared file in bundle: {name}")
            if actual != rec["sha256"]:
                raise FailedError(f"checksum mismatch for {name}: {actual} != {rec['sha256']}")
            if len(data) != rec["bytes"]:
                raise FailedError(f"size mismatch for {name}")
            extracted.append(name)
        missing = sorted(set(declared) - set(members))
        if missing:
            raise FailedError(f"manifest declares missing files: {missing}")
        checks["checksums"] = "ok"

        # 2. ID integrity / qrel coverage / split purity / leakage
        def read_lines(fname: str) -> list[dict[str, Any]]:
            if fname not in extracted:
                return []
            return [json.loads(l) for l in (dest / fname).read_text(encoding="utf-8").splitlines() if l.strip()]

        corpora = {}
        for fname in [f for f in extracted if f.startswith("corpora/") and f.endswith("corpus.jsonl")]:
            key = fname.split("/")[1] if len(fname.split("/")) > 2 else fname
            corpora[key] = {d["doc_id"]: d.get("split") for d in read_lines(fname)}
        queries_by_key: dict[str, dict[str, str]] = {}
        for fname in [f for f in extracted if f.endswith("queries.jsonl")]:
            key = fname
            queries_by_key[key] = {q["query_id"]: q.get("need_id") for q in read_lines(fname)}

        if corpora:
            split_map: dict[str, list[str]] = {}
            for docs in corpora.values():
                for doc_id, split in docs.items():
                    split_map.setdefault(doc_id, []).append(split or "?")
            multi = {d: s for d, s in split_map.items() if len(set(s)) > 1}
            checks["split_purity"] = "ok" if not multi else {"violations": dict(list(multi.items())[:10])}
            if multi:
                raise FailedError(f"doc ids appear in multiple splits: {list(multi)[:5]}")

        for fname in [f for f in extracted if f.endswith("qrels.tsv")]:
            qid_space = set()
            for qfile, qs in queries_by_key.items():
                if Path(qfile).parent == Path(fname).parent:
                    qid_space |= set(qs)
            rows = [l.split("\t") for l in (dest / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
            bad_q = sorted({r[0] for r in rows if qid_space and r[0] not in qid_space})[:10]
            checks.setdefault("qrels", {})[fname] = "ok" if not bad_q else {"unknown_query_ids": bad_q}
            if bad_q:
                raise FailedError(f"qrels reference unknown queries: {bad_q}")

        # leakage: no group positive/negative doc from a corpus may be test-doc used in training
        # (train-only discipline enforced by file naming; qrels for test splits checked above)
        tests = {f for f in extracted if "/test/" in f and f.endswith("qrels.tsv")}
        trains = {f for f in extracted if "/train/" in f and f.endswith("groups.jsonl")}
        if tests and trains:
            test_doc_ids: set[str] = set()
            for t in tests:
                test_doc_ids |= {r[2] if len(r) >= 3 else r[1]
                                 for r in [l.split("\t") for l in (dest / t).read_text().splitlines() if l.strip()]}
            leaked: list[str] = []
            for tr in trains:
                for line in (dest / tr).read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    docs = [g.get("positive_doc_id")] + [n["doc_id"] for n in g.get("negatives", [])]
                    leaked += [d for d in docs if d in test_doc_ids]
            checks["leakage"] = "ok" if not leaked else {"violations": sorted(set(leaked))[:10]}
            if leaked:
                raise FailedError(f"training groups reference test documents: {sorted(set(leaked))[:5]}")

        if manifest.get("fixture") and not expect_fixture:
            raise SecurityError("fixture bundle imported without expect_fixture=True")

    return ImportReport(manifest=manifest, extracted=sorted(extracted), checks=checks)
