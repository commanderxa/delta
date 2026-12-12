"""Optimizers."""

import pytest

import delta
import delta.nn as nn
import delta.optim as optim
from conftest import values


def test_sgd_step():
    layer = nn.Linear(2, 1)
    before = values(layer.weight)
    opt = optim.SGD(layer.parameters(), lr=0.5)
    layer(delta.tensor([[1.0, -2.0]])).sum().backward()
    opt.step()
    # w <- w - lr * grad, with grad = x^T
    assert values(layer.weight) == pytest.approx([before[0] - 0.5, before[1] + 1.0])


def test_sgd_zero_grad():
    layer = nn.Linear(2, 1)
    opt = optim.SGD(layer.parameters(), lr=0.1)
    layer(delta.tensor([[1.0, 1.0]])).sum().backward()
    opt.zero_grad()
    # dropped, like PyTorch's default `set_to_none=True`
    assert layer.weight.grad is None
    assert layer.bias.grad is None


def test_sgd_maximize_flag():
    opt = optim.SGD(nn.Linear(1, 1).parameters(), lr=0.1)
    assert not opt.is_maximize
    opt.maximize()
    assert opt.is_maximize
    opt.minimize()
    assert not opt.is_maximize


@pytest.mark.parametrize("maximize, sign", [(False, -1.0), (True, 1.0)])
def test_sgd_direction(maximize, sign):
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = optim.SGD(layer.parameters(), lr=0.1)
    if maximize:
        opt.maximize()
    layer(delta.tensor([[1.0]])).sum().backward()  # d/dw = 1
    opt.step()
    assert values(layer.weight)[0] == pytest.approx(w + sign * 0.1)


def test_change_lr():
    opt = optim.SGD(nn.Linear(1, 1).parameters(), lr=0.1)
    opt.change_lr(0.5)
    assert opt.lr == pytest.approx(0.05)


def test_training_converges():
    # learn y = 2x + 1
    x = delta.tensor([[1.0], [2.0], [3.0], [4.0]])
    y = delta.tensor([[3.0], [5.0], [7.0], [9.0]])
    model = nn.Linear(1, 1)
    criterion = nn.MSELoss()
    opt = optim.SGD(model.parameters(), lr=0.05)
    for _ in range(500):
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
    assert values(loss)[0] < 1e-6
    assert values(model.weight)[0] == pytest.approx(2.0, abs=1e-3)
    assert values(model.bias)[0] == pytest.approx(1.0, abs=1e-3)
