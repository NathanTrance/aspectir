from aspectir.evaluation.metrics import evaluate_run
from aspectir.opinion.eval import add_implicit_slice, evaluate_opinion_pairs
from aspectir.opinion.extractor import DocOpinionScores, score_documents
from aspectir.opinion.nli import MockNLI
from aspectir.reranking.stage import evaluate_rerank, rerank_stage
from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.schemas import Constraint, DocAnnotations, Opinion, Query


def _gold():
    return {
        "d1": DocAnnotations(doc_id="d1", opinions=[
            Opinion(aspect="food", category_raw="food", sentiment="positive"),
            Opinion(aspect="service", category_raw="service", sentiment="negative"),
        ]),
        "d2": DocAnnotations(doc_id="d2", opinions=[
            Opinion(aspect="food", category_raw="food", sentiment="positive"),
        ]),
        # d3 gold has an implicit opinion (slice)
        "d3": DocAnnotations(doc_id="d3", opinions=[
            Opinion(aspect="place", category_raw="place", sentiment="positive",
                    implicit_opinion=True),
        ]),
    }


def test_pair_f1_perfect():
    gold = _gold()
    pred = {"d1": [("food", "positive"), ("service", "negative")],
            "d2": [("food", "positive")],
            "d3": [("place", "positive")]}
    r = evaluate_opinion_pairs(gold, pred)
    assert r.micro_f1 == 1.0 and r.coverage == 1.0
    assert r.gold_pairs == 4 and r.pred_pairs == 4


def test_pair_f1_counts_errors_separately():
    gold = _gold()
    pred = {"d1": [("food", "positive"), ("food", "negative")],  # miss service-, fp food-
            "d2": [("food", "positive")],
            "d3": []}                                           # fn place+
    r = evaluate_opinion_pairs(gold, pred)
    # d3 empty prediction still counts coverage? pred key exists but empty -> not covered
    assert r.micro_p == pytest_approx(2 / 3, abs=1e-4)  # report rounds to 4dp
    assert r.micro_r == pytest_approx(2 / 4, abs=1e-4)
    r2 = add_implicit_slice(r, gold, pred)
    assert "implicit_docs" in r2.slices and r2.slices["implicit_docs"]["support"] == 1


def test_mock_grid_and_save_load(tmp_path):
    docs_text = {"d1": "The food was great but the service was awful ."}
    gold_map = {docs_text["d1"]: {("food", "positive"), ("service", "negative")}}
    grid = score_documents(docs_text=docs_text, aspects=["food", "service"],
                           sentiments=["positive", "negative"], scorer=MockNLI(gold_map))
    assert grid.fixture_grade is True
    assert grid.get("d1", "food", "positive") == 0.95
    assert grid.get("d1", "service", "positive") == 0.05
    p = tmp_path / "grid.json"
    grid.save(p)
    loaded = DocOpinionScores.load(p)
    assert loaded.get("d1", "food", "positive") == 0.95
    assert loaded.fixture_grade is True


def _query(qid, text, cons, need="restaurant:food+&service-"):
    return Query(query_id=qid, need_id=need, dataset="x", split="test", text=text,
                 constraints=[Constraint(aspect=a, sentiment=s) for a, s in cons],
                 type="two_aspect_conflict", variant="template_1", provenance="template_v1")


def test_rerank_stage_natural_language_promotes_relevant(tmp_path):
    lex = AspectLexicon.load("restaurant")
    docs_text = {
        "d_rev": "The food was great but the service was awful .",
        "d_top": "Great atmosphere and great music all night .",
        "d_part": "Great food and great drinks .",
    }
    gold_map = {docs_text["d_rev"]: {("food", "positive"), ("service", "negative")},
                docs_text["d_top"]: {("ambience", "positive")},
                docs_text["d_part"]: {("food", "positive")}}
    grid = score_documents(docs_text=docs_text, aspects=list(lex.aspects),
                           sentiments=["positive", "negative", "neutral"], scorer=MockNLI(gold_map))

    q = _query("q1", "Great food but poor service.", [("food", "positive"), ("service", "negative")])
    # first stage (adversarial): topical doc on top
    first = {"q1": {"d_top": 5.0, "d_rev": 3.0, "d_part": 2.0}}

    res = rerank_stage(first_stage_run=first, queries=[q], grid=grid, lexicon=lex,
                       lam=0.5, agg="mean", track="natural_language")
    assert res.parse_failures == []
    ranked = sorted(res.run["q1"].items(), key=lambda kv: -kv[1])
    assert ranked[0][0] == "d_rev"          # opinion evidence flips the ranking
    assert res.fixture_grade is True         # mock-grid provenance carried

    # lam=0 must reproduce first stage exactly
    res0 = rerank_stage(first_stage_run=first, queries=[q], grid=grid, lexicon=lex,
                        lam=0.0, track="natural_language")
    assert max(res0.run["q1"], key=res0.run["q1"].get) == "d_top"


def test_rerank_parse_failure_falls_back_and_reports():
    lex = AspectLexicon.load("restaurant")
    grid = DocOpinionScores(doc_scores={}, fixture_grade=True)
    q = _query("q1", "Blah blah unrelated wording.", [("food", "positive")], need="restaurant:food+")
    first = {"q1": {"d1": 2.0, "d2": 1.0}}
    res = rerank_stage(first_stage_run=first, queries=[q], grid=grid, lexicon=lex,
                       lam=0.9, track="natural_language")
    assert res.parse_failures == ["q1"]
    assert res.run["q1"] == {"d1": 2.0, "d2": 1.0}  # UNCHANGED first stage, no gold constraints

    qrels = {"q1": {"d1": 1}}
    out = evaluate_rerank(res, qrels)
    assert out["parse_failures"] == 1 and out["track"] == "natural_language"


def pytest_approx(x, abs=None):
    import pytest

    return pytest.approx(x, abs=abs)
