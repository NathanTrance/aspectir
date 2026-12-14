from aspectir.retrieval import BM25Retriever, tokenize
from aspectir.schemas import Document


def _docs():
    return [
        Document(doc_id="d1", dataset="x", domain="r", split="test",
                 text="The food was fantastic but the service was horrendous .", source_group="x:1"),
        Document(doc_id="d2", dataset="x", domain="r", split="test",
                 text="The dish was delicious but the service was terrible .", source_group="x:2"),
        Document(doc_id="d3", dataset="x", domain="r", split="test",
                 text="The ambience was great but the price was outrageous .", source_group="x:3"),
    ]


def test_tokenize_contract():
    assert tokenize("Great FOOD, but—poor  service!") == ["great", "food", "but", "poor", "service"]


def test_bm25_ranks_target_first():
    r = BM25Retriever(_docs())
    top = r.search("Fantastic food but horrendous service.", top_k=3)
    assert top[0][0] == "d1"
    assert r.num_documents == 3


def test_bm25_deterministic_ties_by_doc_id():
    docs = [
        Document(doc_id="b", dataset="x", domain="r", split="test", text="xylophone", source_group="x"),
        Document(doc_id="a", dataset="x", domain="r", split="test", text="xylophone", source_group="x"),
    ]
    r = BM25Retriever(docs)
    assert [d for d, _ in r.search("xylophone")] == ["a", "b"]


def test_bm25_empty_and_no_hits():
    r = BM25Retriever([])
    assert r.score_all("anything") == {}
    r2 = BM25Retriever(_docs())
    assert r2.score_all("zzz") == {d.doc_id: 0.0 for d in _docs()}
