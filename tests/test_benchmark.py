from aspectir.benchmark import build_benchmark, enumerate_signatures, satisfies_all
from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.datasets import MAMSAdapter
from aspectir.schemas import Constraint, DocAnnotations, Opinion


def _annotations():
    return [
        DocAnnotations(doc_id="d1", opinions=[
            Opinion(aspect="food", category_raw="food", sentiment="positive"),
            Opinion(aspect="service", category_raw="service", sentiment="negative"),
        ]),
        DocAnnotations(doc_id="d2", opinions=[  # partial for food+&service-
            Opinion(aspect="food", category_raw="food", sentiment="positive"),
            Opinion(aspect="service", category_raw="service", sentiment="positive"),
        ]),
        DocAnnotations(doc_id="d3", opinions=[  # reversal
            Opinion(aspect="food", category_raw="food", sentiment="negative"),
            Opinion(aspect="service", category_raw="service", sentiment="positive"),
        ]),
    ]


def test_satisfies_all_and_semantics():
    anns = _annotations()
    q = [Constraint(aspect="food", sentiment="positive"), Constraint(aspect="service", sentiment="negative")]
    assert satisfies_all(anns[0], q) is True
    assert satisfies_all(anns[1], q) is False  # partial != relevant
    assert satisfies_all(anns[0], [Constraint(aspect="food")]) is True  # aspect-only any polarity
    assert satisfies_all(anns[2], [Constraint(aspect="food")]) is True


def test_multi_polarity_aspect_satisfies_requested():
    ann = DocAnnotations(doc_id="d", opinions=[
        Opinion(aspect="food", category_raw="food", sentiment="positive"),
        Opinion(aspect="food", category_raw="food", sentiment="negative"),
    ])
    assert satisfies_all(ann, [Constraint(aspect="food", sentiment="positive")]) is True
    assert satisfies_all(ann, [Constraint(aspect="food", sentiment="negative")]) is True


def test_enumerate_signatures_excludes_same_aspect_conflict():
    lex = AspectLexicon.load("restaurant")
    anns = _annotations()
    sigs = enumerate_signatures(anns, lex)
    for s in sigs:
        aspects = [c.aspect for c in s.constraints]
        assert len(aspects) == len(set(aspects)), "same-aspect conflict leaked into queries"


def test_enumeration_contains_expected_structures():
    lex = AspectLexicon.load("restaurant")
    sigs = enumerate_signatures(_annotations(), lex)
    kinds = {s.kind for s in sigs}
    assert kinds == {"aspect_only", "single_aspect_polarity", "two_aspect_same", "two_aspect_conflict"}
    conflict = [s for s in sigs if s.kind == "two_aspect_conflict"]
    assert any(
        {(c.aspect, c.sentiment) for c in s.constraints} == {("food", "positive"), ("service", "negative")}
        for s in conflict
    )


def test_build_benchmark_qrels_and_queries(fixtures_dir):
    lex = AspectLexicon.load("restaurant")
    train = MAMSAdapter(domain="restaurant", lexicon=lex).ingest(fixtures_dir / "mams/fixture_train.xml")
    test = MAMSAdapter(domain="restaurant", lexicon=lex).ingest(fixtures_dir / "mams/fixture_test.xml")
    corpus, anns, _ = __import__("aspectir.datasets", fromlist=["audit_splits"]).audit_splits(
        train.corpus + test.corpus, train.annotations + test.annotations, dataset="mams_acsa")

    docs = [d for d in corpus if d.split == "test"]
    test_anns = [a for a in anns if a.doc_id in {d.doc_id for d in docs}]
    bench = build_benchmark(dataset="mams_acsa", domain="restaurant", split="test",
                            documents=docs, annotations=test_anns, lexicon=lex)

    by_need = {}
    for q in bench.queries:
        if q.variant == "template_1":  # first deterministic variant per need
            by_need[q.need_id] = q
    assert "restaurant:food+&service-" in by_need
    conflict = by_need["restaurant:food+&service-"]
    assert conflict.type == "two_aspect_conflict"
    assert conflict.text.startswith("Great ")  # deterministic template wording

    qrels_by_query: dict[str, set[str]] = {}
    for qid, did, rel in bench.qrels:
        qrels_by_query.setdefault(qid, set()).add(did)
    assert qrels_by_query[conflict.query_id] == {"mams_acsa:test:2001", "mams_acsa:test:2003"}
    # partial doc 2002 (ambience+/price-) NOT relevant for food+&service-
    assert "mams_acsa:test:2002" not in qrels_by_query[conflict.query_id]
    # both variants of the need share the same qrels
    variant2 = next(q for q in bench.queries
                    if q.need_id == "restaurant:food+&service-" and q.variant == "template_2")
    assert qrels_by_query[variant2.query_id] == {"mams_acsa:test:2001", "mams_acsa:test:2003"}

    # every query has ≥1 qrel (zero-positive needs excluded)
    assert set(qrels_by_query) == {q.query_id for q in bench.queries}
