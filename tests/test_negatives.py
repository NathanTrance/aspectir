from aspectir.negatives import classify_candidate
from aspectir.schemas import Constraint, DocAnnotations, Opinion


def _ann(*pairs, extra=None):
    ops = [Opinion(aspect=a, category_raw=a, sentiment=s) for a, s in pairs]
    if extra:
        ops.extend(Opinion(aspect=a, category_raw=a, sentiment=s) for a, s in extra)
    return DocAnnotations(doc_id="d", opinions=ops)


Q2 = [Constraint(aspect="food", sentiment="positive"),
      Constraint(aspect="service", sentiment="negative")]
Q1 = [Constraint(aspect="food", sentiment="positive")]


def test_polarity_reversal_both_orders():
    assert classify_candidate(Q2, _ann(("food", "negative"), ("service", "positive"))) == "polarity_reversal"
    assert classify_candidate(Q1, _ann(("food", "negative"))) == "polarity_reversal"


def test_partial_satisfaction():
    assert classify_candidate(Q2, _ann(("food", "positive"), ("service", "positive"))) == "partial_satisfaction"
    assert classify_candidate(Q2, _ann(("food", "positive"))) == "partial_satisfaction"
    assert classify_candidate(Q2, _ann(("service", "negative"))) == "partial_satisfaction"


def test_single_constraint_never_partial():
    assert classify_candidate(Q1, _ann(("food", "negative"))) == "polarity_reversal"  # not partial
    assert classify_candidate(Q1, _ann(("food", "neutral"))) == "annotation_missing"


def test_aspect_substitution():
    # ambience+ while food (wanted +) missing → substitution
    assert classify_candidate(Q2, _ann(("service", "neutral"), ("ambience", "positive"))) == "aspect_substitution"
    assert classify_candidate(Q1, _ann(("ambience", "positive"))) == "aspect_substitution"


def test_annotation_missing_neutral_and_absent_opinion():
    assert classify_candidate(Q2, _ann(("food", "neutral"), ("service", "neutral"))) == "annotation_missing"


def test_topical_when_no_required_aspect_present():
    assert classify_candidate(Q2, _ann(("ambience", "positive"))) == "topical"
    assert classify_candidate(Q2, DocAnnotations(doc_id="d", opinions=[])) == "topical"


def test_reversal_takes_precedence_over_partial():
    # satisfied: none; food opposed, service satisfied? → partial (service- present)
    ann = _ann(("food", "negative"), ("service", "negative"))
    assert classify_candidate(Q2, ann) == "partial_satisfaction"

    # satisfied: none, both aspects annotated, food opposed → reversal
    ann = _ann(("food", "negative"), ("service", "neutral"))
    assert classify_candidate(Q2, ann) == "polarity_reversal"


from aspectir.ids import query_id_for  # noqa: E402


def _query(i, need, cons):
    from aspectir.schemas import Query

    return Query(query_id=f"q:1:test:{i:04d}:0", need_id=need, dataset="x", split="test",
                 text="t", constraints=cons,
                 type="two_aspect_conflict" if len(cons) > 1 else "single_aspect_polarity",
                 variant="template_1", provenance="t")


def test_mining_filters_all_known_positives_across_variants():
    from aspectir.negatives import mine_negative_groups

    q = _query(1, "restaurant:food+&service-", Q2)
    # a doc positive for the SAME need under another variant must never be a negative
    anns = {
        "pos": _ann(("food", "positive"), ("service", "negative")),
        "pos2": _ann(("food", "positive"), ("service", "negative")),
        "rev": _ann(("food", "negative"), ("service", "positive")),
        "part": _ann(("food", "positive"), ("service", "positive")),
    }
    import uuid

    scores = [(d, 1.0 / (i + 1)) for i, d in enumerate(["pos", "pos2", "rev", "part"])]
    groups, report = mine_negative_groups(
        queries=[q], qrels={q.query_id: ["pos"]},
        annotations_by_doc=anns, candidate_scores={q.query_id: scores},
    )
    picked = {n.doc_id for n in groups[0].negatives}
    assert "pos" not in picked
    assert report.excluded_known_positives >= 1  # pos2 was filtered as need-level positive


def test_mining_distribution_and_determinism():
    from aspectir.negatives import mine_negative_groups

    q = _query(7, "restaurant:food+&service-", Q2)
    anns = {
        "pos": _ann(("food", "positive"), ("service", "negative")),
        "rev": _ann(("food", "negative"), ("service", "positive")),
        "part": _ann(("food", "positive"), ("service", "positive")),
        "sub": _ann(("ambience", "positive")),
        "top": _ann(("price", "neutral")),
    }
    scores = [(d, float(5 - i)) for i, d in enumerate(["rev", "part", "sub", "top", "pos"])]
    run = mine_negative_groups(queries=[q], qrels={q.query_id: ["pos"]},
                               annotations_by_doc=anns, candidate_scores={q.query_id: scores})
    run_again = mine_negative_groups(queries=[q], qrels={q.query_id: ["pos"]},
                                     annotations_by_doc=anns, candidate_scores={q.query_id: scores})
    types_a = [n.type for n in run[0][0].negatives]
    types_b = [n.type for n in run_again[0][0].negatives]
    assert types_a == types_b  # deterministic selection
    assert set(types_a) >= {"polarity_reversal", "partial_satisfaction"}
    assert "pos" not in {n.doc_id for n in run[0][0].negatives}
    assert run[1].distribution["polarity_reversal"] >= 1


def test_group_builder_removes_false_negatives():
    from aspectir.schemas import TrainingGroup
    from aspectir.training import build_training_groups

    qa = _query(1, "n1", Q2)
    qb = _query(2, "n1", Q2)  # same need, other variant
    mined = {
        qa.query_id: TrainingGroup(query_id=qa.query_id, positive_doc_id="posA", negatives=[
            {"doc_id": "posB", "type": "topical", "source": "real"},   # positive of variant b
            {"doc_id": "clean", "type": "topical", "source": "real"},
        ]),
    }
    groups, report = build_training_groups(
        [qa, qb], {qa.query_id: ["posA"], qb.query_id: ["posB"]}, mined)
    assert groups[0].negatives[0].doc_id == "clean"
    assert report.removed_false_negatives == 1
