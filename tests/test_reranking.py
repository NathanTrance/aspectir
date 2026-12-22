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


def test_fuse_raw_normalization_keeps_scale():
    import pytest

    ir = {"a": 0.03, "b": 0.01}  # e.g. RRF scores: tiny next to opinion scores
    op = {"a": 0.2, "b": 0.9}
    raw = fuse(ir, op, lam=0.5, normalization="raw")
    assert raw["a"] == pytest.approx(0.5 * 0.03 + 0.5 * 0.2)
    assert rank(raw)[0][0] == "b"  # opinion dominates when IR scores are tiny
    mm = fuse(ir, op, lam=0.5)  # min-max: both signals span [0, 1]
    assert mm == {"a": pytest.approx(0.5), "b": pytest.approx(0.5)}


def test_fuse_unknown_normalization():
    import pytest

    with pytest.raises(ValueError):
        fuse({"a": 1.0}, {"a": 1.0}, lam=0.5, normalization="zscore")  # type: ignore[arg-type]
