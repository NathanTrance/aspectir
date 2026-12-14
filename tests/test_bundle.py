import io
import json
import tarfile

import pytest

from aspectir.bundle import (
    BundleFiles,
    build_manifest,
    export_bundle,
    import_bundle,
)
from aspectir.errors import FailedError, SecurityError


def _make(tmp_path, payload_files=None, fixture=True):
    d = tmp_path / "prepared"
    d.mkdir()
    (d / "corpus.jsonl").write_text(
        json.dumps({"doc_id": "x:test:0001", "dataset": "x", "domain": "r",
                    "split": "test", "text": "hi", "source_group": "x:1"}) + "\n",
        encoding="utf-8")
    files = BundleFiles()
    files.add_path("corpora/x/test/corpus.jsonl", d / "corpus.jsonl")
    if payload_files:
        for name, payload in payload_files.items():
            files.add_json(name, payload)
    manifest = build_manifest(files, version="v0-test", stats={"x": 1},
                              provenance={"api_key": "sk-x", "note": "stripped in tests"},
                              fixture=fixture)
    out = tmp_path / "bundle.tar.gz"
    export_bundle(out, manifest, files, allow_fixture=True)
    return out, manifest


def test_roundtrip_checksums_and_checks(tmp_path):
    out, manifest = _make(tmp_path)
    rep = import_bundle(out, tmp_path / "in", expect_fixture=True)
    assert "corpora/x/test/corpus.jsonl" in rep.extracted
    assert rep.checks["checksums"] == "ok"
    assert rep.manifest["bundle_version"] == "v0-test"


def test_manifest_strips_credential_like_provenance(tmp_path):
    _, manifest = _make(tmp_path)
    assert manifest["provenance"]["api_key"] == "***removed***"


def test_manifest_holds_no_secrets(tmp_path):
    d = tmp_path / "p"; d.mkdir()
    (d / "f.jsonl").write_text("{}", encoding="utf-8")
    files = BundleFiles(); files.add_path("corpora/x/f.jsonl", d / "f.jsonl")
    manifest = build_manifest(files, version="v1", fixture=False,
                              provenance={"api_key": "sk-SECRET", "base_url": "http://x/v1",
                                          "note": "ok"})
    body = json.dumps(manifest)
    assert "sk-SECRET" not in body
    assert manifest["provenance"]["api_key"] == "***removed***"
    assert manifest["provenance"]["base_url"] == "***removed***"
    assert manifest["provenance"]["note"] == "ok"


def test_tampered_file_fails_checksum(tmp_path):
    out, _ = _make(tmp_path)
    # rebuild archive with modified content under same name
    with tarfile.open(out) as tf:
        members = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
    members["corpora/x/test/corpus.jsonl"] = members["corpora/x/test/corpus.jsonl"].replace(b"hi", b"HA!")
    with tarfile.open(out, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    with pytest.raises(FailedError, match="checksum"):
        import_bundle(out, tmp_path / "in2", expect_fixture=True)


def test_symlink_rejected(tmp_path):
    raw = tmp_path / "evil.tar.gz"
    with tarfile.open(raw, "w:gz") as tf:
        info = tarfile.TarInfo("manifest.json")
        body = json.dumps({"schema_version": "1.0", "files": [], "stats": {},
                           "validation_report": {}, "provenance": {}}).encode()
        info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
        link = tarfile.TarInfo("corpora/evil")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)
    with pytest.raises(SecurityError, match="symlink"):
        import_bundle(raw, tmp_path / "in3")


def test_path_traversal_rejected(tmp_path):
    raw = tmp_path / "evil2.tar.gz"
    with tarfile.open(raw, "w:gz") as tf:
        info = tarfile.TarInfo("manifest.json")
        body = json.dumps({"schema_version": "1.0", "files": [], "stats": {},
                           "validation_report": {}, "provenance": {}}).encode()
        info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
        bad = tarfile.TarInfo("../escape.txt")
        bad.size = 3
        tf.addfile(bad, io.BytesIO(b"xxx"))
    with pytest.raises(SecurityError, match="unsafe path"):
        import_bundle(raw, tmp_path / "in4")


def test_schema_mismatch_rejected(tmp_path):
    raw = tmp_path / "old.tar.gz"
    with tarfile.open(raw, "w:gz") as tf:
        info = tarfile.TarInfo("manifest.json")
        body = json.dumps({"schema_version": "9.0", "files": [], "stats": {},
                           "validation_report": {}, "provenance": {}}).encode()
        info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
    with pytest.raises(FailedError, match="schema"):
        import_bundle(raw, tmp_path / "in5")


def test_fixture_bundle_needs_explicit_expectation(tmp_path):
    out, _ = _make(tmp_path)
    with pytest.raises(SecurityError, match="fixture"):
        import_bundle(out, tmp_path / "in6", expect_fixture=False)


def test_leakage_check_groups_vs_test(tmp_path):
    import json as _json

    def _groups_jsonl(groups):
        return "\n".join(_json.dumps(g) for g in groups) + "\n"

    good_groups = [{"query_id": "q:1", "positive_doc_id": "x:train:1", "negatives": []}]
    # need a test qrels to define test docs; use raw text (TSV must not be JSON-encoded)
    files = BundleFiles()
    files.add_text("corpora/x/train/groups.jsonl", _groups_jsonl(good_groups))
    files.add_text("corpora/x/test/qrels.tsv", "q:2\t0\tx:test:9\t1\n")
    manifest = build_manifest(files, version="v1", fixture=True)
    path = tmp_path / "leak.tar.gz"
    export_bundle(path, manifest, files, allow_fixture=True)
    rep = import_bundle(path, tmp_path / "in7", expect_fixture=True)
    assert rep.checks["leakage"] == "ok"

    bad_groups = [{"query_id": "q:1", "positive_doc_id": "x:test:9", "negatives": []}]
    files2 = BundleFiles()
    files2.add_text("corpora/x/train/groups.jsonl", _groups_jsonl(bad_groups))
    files2.add_text("corpora/x/test/qrels.tsv", "q:2\t0\tx:test:9\t1\n")
    manifest2 = build_manifest(files2, version="v2", fixture=True)
    path2 = tmp_path / "leak2.tar.gz"
    export_bundle(path2, manifest2, files2, allow_fixture=True)
    with pytest.raises(FailedError, match="test documents"):
        import_bundle(path2, tmp_path / "in8", expect_fixture=True)
