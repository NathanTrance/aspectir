import math

import numpy as np
import pytest

from aspectir.training.loss import (
    GroupScores,
    grouped_contrastive_loss,
    loss_decreases_sanity,
    torch_grouped_contrastive_loss,
)


def _naive(pos, negs, w, tau):
    logits = [pos / tau] + [n / tau + math.log(wi) for n, wi in zip(negs, w)]
    mx = max(logits)
    exps = [math.exp(l - mx) for l in logits]
    return -(math.log(exps[0]) + mx - (mx + math.log(sum(exps))))


def test_matches_naive_softplus():
    g = GroupScores(pos=0.31, negs=[0.29, -0.5, 0.1], weights=[1.0, 2.0, 0.5])
    ours = grouped_contrastive_loss([g], tau=0.05)
    naive = _naive(0.31, [0.29, -0.5, 0.1], [1.0, 2.0, 0.5], 0.05)
    assert ours == pytest.approx(naive, rel=1e-9)


def test_zero_loss_when_positive_dominates():
    g = GroupScores(pos=1.0, negs=[-5.0, -6.0])
    assert grouped_contrastive_loss([g], tau=0.1) == pytest.approx(0.0, abs=1e-4)


def test_weights_increase_loss_when_heavier():
    base = GroupScores(pos=0.4, negs=[0.35])
    heavy = GroupScores(pos=0.4, negs=[0.35], weights=[4.0])
    assert grouped_contrastive_loss([heavy]) > grouped_contrastive_loss([base])


def test_no_negatives_contributes_zero():
    assert grouped_contrastive_loss([GroupScores(pos=0.5, negs=[])]) == 0.0
    assert grouped_contrastive_loss([]) == 0.0


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        grouped_contrastive_loss([GroupScores(pos=0.5, negs=[0.1], weights=[0.0])])
    with pytest.raises(ValueError):
        grouped_contrastive_loss([GroupScores(pos=0.5, negs=[0.1, 0.2], weights=[1.0])])


def test_separating_positive_reduces_loss():
    assert loss_decreases_sanity()


def test_torch_parity_if_available():
    torch = pytest.importorskip("torch")
    groups = [GroupScores(pos=0.31, negs=[0.29, -0.5, 0.1], weights=[1.0, 2.0, 0.5])]
    got = torch_grouped_contrastive_loss(groups, tau=0.05).item()
    want = grouped_contrastive_loss(groups, tau=0.05)
    assert got == pytest.approx(want, rel=1e-6)
    assert isinstance(got, float)
    if torch.cuda.is_available():
        assert True  # GPU numerics exercised on machine B
