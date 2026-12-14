import numpy as np
import pytest

from aspectir.retrieval import (
    BM25Retriever,
    HashingEncoder,
    build_dense_index,
    rrf_fuse,
)
from aspectir.schemas import Document


def _docs():
    return [
        Document(doc_id="d1", dataset="x", domain="r", split="test",
                 text="food great service awful", source_group="x:1"),
        Document(doc_id="d2", dataset="x", domain="r", split="test",
                 text="food great service great", source_group="x:2"),
        Document(doc_id="d3", dataset="x", domain="r", split="test",
                 text="screen dull battery impressive", source_group="x:3"),
    ]


def test_hashing_encoder_deterministic_and_normalized():
    e = HashingEncoder(128)
    v1 = e.encode_queries(["food great"])[0]
    v2 = e.encode_queries(["food great"])[0]
    assert np.allclose(v1, v2)
    assert pytest.approx(np.linalg.norm(v1)) == 1.0
    assert v1.shape == (128,)


def test_dense_index_retrieval_fixture():
    idx = build_dense_index(_docs(), HashingEncoder(256))
    q = HashingEncoder(256).encode_queries(["food great"])[0]
    top = idx.search(q, top_k=3)
    assert top[0][0] in {"d1", "d2"}  # lexical overlap decides; d3 excluded
    scores = idx.score_all(q)
    assert set(scores) == {"d1", "d2", "d3"}


def test_rrf_fusion_combines_systems():
    r1 = {"q": {"a": 5.0, "b": 1.0}}
    r2 = {"q": {"b": 9.0, "a": 0.1}}
    fused = rrf_fuse([r1, r2])
    # a: 1/61 + 1/62; b: 1/62 + 1/61 -> tie-ish; both beat nothing
    assert set(fused["q"]) == {"a", "b"}
    assert pytest.approx(fused["q"]["a"], abs=1e-9) == 1 / 61 + 1 / 62


def test_rrf_missing_query_in_one_system():
    r1 = {"q1": {"a": 1.0}}
    r2 = {}
    fused = rrf_fuse([r1, r2])
    assert fused["q1"]["a"] == pytest.approx(1 / 61)


def test_bm25_dense_agree_on_clear_case():
    docs = _docs()
    bm25 = BM25Retriever(docs).search("food", top_k=3)
    idx = build_dense_index(docs, HashingEncoder())
    dense = idx.search(HashingEncoder().encode_queries(["food"])[0], top_k=3)
    assert bm25[0][0] == dense[0][0]
