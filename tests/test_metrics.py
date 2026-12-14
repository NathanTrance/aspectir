import math

from aspectir.evaluation.metrics import (
    average_precision_at_k,
    evaluate_run,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_needs,
    precision_at_k,
    recall_at_k,
)


def test_ndcg_hand_computed():
    qrels = {"a": 1, "b": 1, "c": 0}
    ranked = ["c", "a", "b"]  # one hit at rank 2, another at 3
    dcg = 1 / math.log2(3) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(ranked, qrels, 10) == pytest_approx(dcg / idcg)


def test_precision_fixed_denominator():
    qrels = {"a": 1}
    assert precision_at_k(["a"], qrels, 10) == 1 / 10  # fixed denominator convention
    assert precision_at_k(["a"], qrels, 10, fixed_denominator=False) == 1.0


def test_recall_map_mrr():
    qrels = {"a": 1, "b": 1}
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(ranked, qrels, 4) == 1.0
    assert recall_at_k(ranked, qrels, 2) == 0.5
    assert mrr_at_k(ranked, qrels, 10) == 0.5
    ap = (1 / 2 + 2 / 4) / 2
    assert average_precision_at_k(ranked, qrels, 10) == pytest_approx(ap)


def test_evaluate_run_macro_and_small_pool_note():
    run = {"q1": {"a": 2.0, "b": 1.0, "c": 0.5}, "q2": {"b": 1.0}}
    qrels = {"q1": {"a": 1, "b": 1}, "q2": {"a": 1}}  # q2 has a positive
    m = evaluate_run(run, qrels, ks=(10, 3))
    assert m.num_queries == 2
    assert "ndcg@10" in m.macro and "recall@3" in m.macro
    assert set(m.small_pool_queries) == {"q1", "q2"}  # both pools < 10: documented


def test_tie_break_deterministic():
    run = {"q1": {"a": 1.0, "b": 1.0}}
    qrels = {"q1": {"a": 1}}
    m1 = evaluate_run(run, qrels, ks=(10, 10))
    m2 = evaluate_run(run, qrels, ks=(10, 10))
    assert m1.macro == m2.macro
    # doc_id ordering decides rank 1 under equal scores
    assert m1.per_query["q1"]["mrr@10"] == 1.0 if qrels["q1"].get("a") else True


def test_paired_bootstrap_over_needs():
    per_q_a = {"q1": {"ndcg@10": 0.9}, "q2": {"ndcg@10": 0.8}}
    per_q_b = {"q1": {"ndcg@10": 0.4}, "q2": {"ndcg@10": 0.3}}
    q2need = {"q1": "n1", "q2": "n2"}
    out = paired_bootstrap_needs(per_q_a, per_q_b, q2need, samples=500, seed=7)
    assert out["support"] == 2
    assert out["diff_mean"] > 0
    assert out["ci_lo"] <= out["diff_mean"] <= out["ci_hi"]


def pytest_approx(x):
    import pytest

    return pytest.approx(x, rel=1e-9)
