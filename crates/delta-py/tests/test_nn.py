"""Layers, activations, losses and the Python Module base class."""

import math
import subprocess
import sys

import pytest

import delta
import delta.nn as nn
import delta.nn.functional as F
from conftest import values


def test_linear_shapes():
    layer = nn.Linear(4, 3)
    assert layer.weight.shape == [4, 3]
    assert layer.bias is not None
    assert layer(delta.zeros([5, 4])).shape == [5, 3]


def test_linear_without_bias():
    layer = nn.Linear(4, 3, bias=False)
    assert layer.bias is None
    assert len(layer.parameters()) == 1
    # no bias: a zero input gives a zero output
    assert values(layer(delta.zeros([2, 4]))) == [0.0] * 6


def test_linear_init_range():
    k = 1 / math.sqrt(16)
    for v in values(nn.Linear(16, 8).weight):
        assert -k <= v <= k


def test_linear_computes_x_w_plus_b():
    layer = nn.Linear(3, 2)
    x = delta.tensor([[1.0, -2.0, 0.5]])
    expected = x @ layer.weight.data + layer.bias.data
    assert values(layer(x)) == pytest.approx(values(expected))


def test_linear_parameters_get_gradients():
    layer = nn.Linear(3, 2)
    layer(delta.tensor([[1.0, 2.0, 3.0]])).sum().backward()
    assert any(g != 0.0 for g in layer.weight.grad)
    assert layer.bias.grad == [1.0, 1.0]


def test_module_collects_nested_parameters():
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(2, 4)
            self.fc2 = nn.Linear(4, 1, bias=False)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    model = MLP()
    assert len(model.parameters()) == 3  # fc1.weight, fc1.bias, fc2.weight
    assert model(delta.ones([5, 2])).shape == [5, 1]


def test_module_is_abstract():
    with pytest.raises(TypeError):
        nn.Module()


def test_relu():
    assert values(F.relu(delta.tensor([-1.0, 0.0, 2.0]))) == [0.0, 0.0, 2.0]


def test_sigmoid():
    out = values(F.sigmoid(delta.tensor([0.0, 2.0])))
    assert out == pytest.approx([0.5, 1 / (1 + math.exp(-2))])


def test_softmax_1d():
    out = values(F.softmax(delta.tensor([1.0, 1.0]), 0))
    assert out == pytest.approx([0.5, 0.5])


def test_softmax_first_dim():
    # columns sum to one
    out = values(F.softmax(delta.tensor([[1.0, 2.0], [3.0, 5.0]]), 0))
    assert [out[0] + out[2], out[1] + out[3]] == pytest.approx([1.0, 1.0])


def test_softmax_rows_sum_to_one():
    out = values(F.softmax(delta.tensor([[1.0, 2.0], [3.0, 5.0]]), -1))
    assert out[0] + out[1] == pytest.approx(1.0)
    assert out[2] + out[3] == pytest.approx(1.0)
    assert out[1] == pytest.approx(math.exp(2) / (math.exp(1) + math.exp(2)))


def test_mse_loss():
    a = delta.tensor([1.0, 2.0, 3.0])
    b = delta.tensor([1.0, 0.0, 0.0])
    assert values(nn.MSELoss()(a, b)) == pytest.approx([13 / 3])
    assert values(nn.MSELoss(nn.Reduction.SUM)(a, b)) == pytest.approx([13.0])
    assert values(nn.MSELoss().measure(a, b)) == pytest.approx([13 / 3])


def test_mse_loss_gradient():
    a = delta.tensor([1.0, 2.0, 3.0])
    nn.MSELoss()(a, delta.tensor([1.0, 0.0, 0.0])).backward()
    # d/da mean((a - b)^2) = 2 (a - b) / n
    assert a.grad == pytest.approx([0.0, 4 / 3, 2.0])


def test_parameter_grad_is_property():
    layer = nn.Linear(2, 1)
    assert layer.weight.grad is None  # no backward yet
    layer(delta.tensor([[1.0, 2.0]])).sum().backward()
    assert layer.weight.grad == pytest.approx([1.0, 2.0])  # a property, not a method


def test_parameter_wraps_tensor():
    p = nn.Parameter(delta.tensor([[1.0, 2.0]]))
    assert p.shape == [1, 2]
    assert values(p) == [1.0, 2.0]
    assert values(p.data) == [1.0, 2.0]


def test_from_delta_import_nn():
    # in a fresh interpreter: here `delta.nn` is already imported correctly
    code = "from delta import nn, optim; assert nn.Linear and nn.Module and optim.SGD"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_loss_keyword_arguments():
    # PyTorch names: loss(input, target)
    a = delta.tensor([1.0, 2.0, 3.0])
    b = delta.tensor([1.0, 0.0, 0.0])
    assert values(nn.MSELoss()(input=a, target=b)) == pytest.approx([13 / 3])
    assert values(nn.MSELoss().measure(target=b, input=a)) == pytest.approx([13 / 3])


def test_cross_entropy_loss_constructor():
    assert repr(nn.CrossEntropyLoss()) == "CrossEntropyLoss()"
    nn.CrossEntropyLoss(weight=delta.tensor([0.2, 0.3, 0.5]))
    nn.CrossEntropyLoss(reduction=nn.Reduction.SUM)
    nn.CrossEntropyLoss(reduction=None)


# ── CrossEntropyLoss ────────────────────────────────────────────────────────
# logits [[1, 2, 3], [1, 0, -1]], targets: classes [2, 1]

LOGITS = [[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]]


def test_cross_entropy_class_indices():
    loss = nn.CrossEntropyLoss()(delta.tensor(LOGITS), delta.tensor([2.0, 1.0]))
    assert values(loss) == pytest.approx([0.9076059644443805])


def test_cross_entropy_probabilities_and_no_reduction():
    one_hot = delta.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    loss = nn.CrossEntropyLoss(reduction=None)(delta.tensor(LOGITS), one_hot)
    assert values(loss) == pytest.approx([0.4076059644443806, 1.4076059644443804])


def test_cross_entropy_weighted_mean():
    # PyTorch divides by the weights of the target classes: sum(l_n) / sum(w[y_n])
    loss = nn.CrossEntropyLoss(weight=delta.tensor([0.2, 0.3, 0.5]))(
        delta.tensor(LOGITS), delta.tensor([2.0, 1.0])
    )
    assert values(loss) == pytest.approx([0.7826059644443806])


def test_cross_entropy_gradient():
    # d(mean loss)/d(logits) = (softmax - one_hot) / N
    x = delta.tensor(LOGITS)
    nn.CrossEntropyLoss()(x, delta.tensor([2.0, 1.0])).backward()
    assert x.grad == pytest.approx(
        [0.04501528658519022, 0.12236423552739879, -0.16737952211258916,
         0.33262047788741095, -0.37763576447260117, 0.04501528658519022]
    )


def test_one_hot():
    out = F.one_hot(delta.tensor([2.0, 0.0]), 3)
    assert out.shape == [2, 3]
    assert values(out) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]


def test_log_softmax_matches_log_of_softmax():
    x = delta.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]])
    want = [math.log(v) for v in values(F.softmax(x, -1))]
    assert values(delta.log_softmax(x)) == pytest.approx(want)


def test_log_softmax_dim0_and_large_logits():
    out = values(delta.log_softmax(delta.tensor([1000.0, 0.0]), 0))
    assert out == pytest.approx([0.0, -1000.0])


def test_log_softmax_gradient():
    # d(sum(w * log_softmax(x)))/dx = w - softmax(x) * sum(w)
    x = delta.tensor([1.0, 2.0, 3.0])
    w = delta.tensor([1.0, 0.0, 0.0])
    (delta.log_softmax(x, 0) * w).sum().backward()
    s = values(F.softmax(delta.tensor([1.0, 2.0, 3.0]), 0))
    assert x.grad == pytest.approx([1 - s[0], -s[1], -s[2]])
