"""Known bugs, written as the behaviour we want.

These are `xfail(strict=True)`: once a bug is fixed the test starts passing,
pytest reports it as XPASS (a failure), and the test should move to the
regular test files.
"""

import pytest

import delta
import delta.nn as nn
import delta.nn.functional as F
from conftest import values


@pytest.mark.xfail(strict=True, reason="softmax only supports the last dim of a >=2-D tensor")
def test_softmax_1d():
    out = values(F.softmax(delta.tensor([1.0, 1.0]), 0))
    assert out == pytest.approx([0.5, 0.5])


# ── CrossEntropyLoss is not finished ────────────────────────────────────────
# logits [[1, 2, 3], [1, 0, -1]], targets: classes [2, 1]

LOGITS = [[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]]


@pytest.mark.xfail(strict=True, reason="CrossEntropyLoss is not finished")
def test_cross_entropy_class_indices():
    loss = nn.CrossEntropyLoss()(delta.tensor(LOGITS), delta.tensor([2.0, 1.0]))
    assert values(loss) == pytest.approx([0.9076059644443805])


@pytest.mark.xfail(strict=True, reason="CrossEntropyLoss is not finished")
def test_cross_entropy_probabilities_and_no_reduction():
    one_hot = delta.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    loss = nn.CrossEntropyLoss(reduction=None)(delta.tensor(LOGITS), one_hot)
    assert values(loss) == pytest.approx([0.4076059644443806, 1.4076059644443804])


@pytest.mark.xfail(strict=True, reason="CrossEntropyLoss is not finished")
def test_cross_entropy_weighted_mean():
    # PyTorch divides by the weights of the target classes: sum(l_n) / sum(w[y_n])
    loss = nn.CrossEntropyLoss(weight=delta.tensor([0.2, 0.3, 0.5]))(
        delta.tensor(LOGITS), delta.tensor([2.0, 1.0])
    )
    assert values(loss) == pytest.approx([0.7826059644443806])


@pytest.mark.xfail(strict=True, reason="CrossEntropyLoss is not finished")
def test_cross_entropy_gradient():
    # d(mean loss)/d(logits) = (softmax - one_hot) / N
    x = delta.tensor(LOGITS)
    nn.CrossEntropyLoss()(x, delta.tensor([2.0, 1.0])).backward()
    assert x.grad == pytest.approx(
        [0.04501528658519022, 0.12236423552739879, -0.16737952211258916,
         0.33262047788741095, -0.37763576447260117, 0.04501528658519022]
    )
