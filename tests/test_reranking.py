from aspectir.reranking import aggregate, fuse, minmax, rank


def test_minmax_constant_guard():
    assert minmax({"a": 3.0, "b": 3.0}) == {"a": 1.0, "b": 1.0}
    assert minmax({"a": 0.0, "b": 1.0}) == {"a": 0.0, "b": 1.0}


def test_aggregators():
    import pytest

    xs = [0.8, 0.4]
    assert aggregate(xs, "mean") == pytest.approx(0.6)
    assert aggregate(xs, "product") == pytest.approx(0.32)
    assert aggregate(xs, "min") == pytest.approx(0.4)


def test_fuse_lambda_extremes():
    ir = {"a": 1.0, "b": 0.5}
    op = {"a": 0.0, "b": 1.0}
    fused = fuse(ir, op, lam=1.0)
    assert rank(fused)[0][0] == "b"
    fused0 = fuse(ir, op, lam=0.0)
    assert rank(fused0)[0][0] == "a"


def test_fuse_lambda_must_be_valid():
    import pytest

    with pytest.raises(ValueError):
        fuse({}, {}, lam=1.5)


def test_rank_tiebreak_by_doc_id():
    assert [d for d, _ in rank({"b": 0.5, "a": 0.5})] == ["a", "b"]
