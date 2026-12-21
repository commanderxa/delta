"""Optimizers."""

import math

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


# ---- Adagrad, Adam, AdamW, Lion ----

ALL = {
    "SGD": lambda p: optim.SGD(p, lr=0.1),
    "Adagrad": lambda p: optim.Adagrad(p, lr=0.1),
    "RMSprop": lambda p: optim.RMSprop(p, lr=0.1),
    "Adam": lambda p: optim.Adam(p, lr=0.1),
    "AdamW": lambda p: optim.AdamW(p, lr=0.1, weight_decay=0.0),
    "Lion": lambda p: optim.Lion(p, lr=0.1),
}


def step_with_grad(opt, layer, g):
    """One step with `layer.weight.grad == g` (the loss is `g · w · 1`)."""
    opt.zero_grad()
    (layer(delta.tensor([[1.0]])) * g).sum().backward()
    opt.step()


def test_defaults_match_pytorch():
    p = nn.Linear(1, 1).parameters()
    assert optim.Adagrad(p).lr == pytest.approx(1e-2)
    assert optim.RMSprop(p).lr == pytest.approx(1e-2)
    assert optim.Adam(p).lr == pytest.approx(1e-3)
    assert optim.AdamW(p).lr == pytest.approx(1e-3)
    assert optim.Lion(p).lr == pytest.approx(1e-4)


@pytest.mark.parametrize("name", ["Adam", "AdamW", "Lion"])
@pytest.mark.parametrize("g", [3.0, -0.5])
def test_first_step_moves_by_lr(name, g):
    # Adam's bias-corrected first step and every Lion step are ±lr
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = ALL[name](layer.parameters())
    step_with_grad(opt, layer, g)
    sign = 1.0 if g > 0 else -1.0
    assert values(layer.weight)[0] == pytest.approx(w - sign * 0.1, abs=1e-6)


def test_adam_negative_gradient_stays_finite():
    # regression: `v` used g instead of g², so this gave NaN
    layer = nn.Linear(1, 1, bias=False)
    opt = optim.Adam(layer.parameters(), lr=0.01)
    for _ in range(3):
        step_with_grad(opt, layer, -1.0)
    assert math.isfinite(values(layer.weight)[0])


def test_adagrad_two_steps():
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = optim.Adagrad(layer.parameters(), lr=0.1)
    step_with_grad(opt, layer, 2.0)  # s = 4: 0.1 * 2 / 2
    step_with_grad(opt, layer, 1.0)  # s = 5: 0.1 * 1 / √5
    assert values(layer.weight)[0] == pytest.approx(w - 0.1 - 0.1 / math.sqrt(5))


def test_rmsprop_two_steps():
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = optim.RMSprop(layer.parameters(), lr=0.01, alpha=0.9)
    v, expected = 0.0, w
    for g in [2.0, -1.0]:
        step_with_grad(opt, layer, g)
        v = 0.9 * v + 0.1 * g * g
        expected -= 0.01 * g / (math.sqrt(v) + 1e-8)
    assert values(layer.weight)[0] == pytest.approx(expected)


def test_rmsprop_first_step_is_large():
    # no bias correction: lr / sqrt(1 - alpha) = 10 * lr for alpha = 0.99
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = optim.RMSprop(layer.parameters(), lr=0.01)
    step_with_grad(opt, layer, 5.0)
    assert values(layer.weight)[0] == pytest.approx(w - 0.1, abs=1e-6)


def test_adamw_weight_decay():
    # a zero gradient leaves only the decay: w * (1 - lr * weight_decay)
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.5)
    step_with_grad(opt, layer, 0.0)
    assert values(layer.weight)[0] == pytest.approx(w * 0.95)


@pytest.mark.parametrize("name", ["Adagrad", "RMSprop", "Adam", "AdamW", "Lion"])
def test_maximize(name):
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = ALL[name](layer.parameters())
    opt.maximize()
    assert opt.is_maximize
    step_with_grad(opt, layer, 1.0)
    assert values(layer.weight)[0] > w


@pytest.mark.parametrize("name", ["Adagrad", "RMSprop", "Adam", "AdamW", "Lion"])
def test_zero_grad_and_change_lr(name):
    layer = nn.Linear(1, 1)
    opt = ALL[name](layer.parameters())
    layer(delta.tensor([[1.0]])).sum().backward()
    opt.zero_grad()
    assert layer.weight.grad is None
    opt.change_lr(0.5)
    assert opt.lr == pytest.approx(0.05)


@pytest.mark.parametrize("name, lr, steps", [
    ("Adagrad", 0.5, 500),
    ("RMSprop", 0.01, 1000),
    ("Adam", 0.05, 1000),
    ("AdamW", 0.05, 1000),
    ("Lion", 0.005, 2000),
])
def test_new_optimizers_converge(name, lr, steps):
    # learn y = 2x + 1
    x = delta.tensor([[1.0], [2.0], [3.0], [4.0]])
    y = delta.tensor([[3.0], [5.0], [7.0], [9.0]])
    model = nn.Linear(1, 1)
    criterion = nn.MSELoss()
    make = {
        "Adagrad": lambda p: optim.Adagrad(p, lr=lr),
        "RMSprop": lambda p: optim.RMSprop(p, lr=lr),
        "Adam": lambda p: optim.Adam(p, lr=lr),
        "AdamW": lambda p: optim.AdamW(p, lr=lr, weight_decay=0.0),
        "Lion": lambda p: optim.Lion(p, lr=lr),
    }[name]
    opt = make(model.parameters())
    for _ in range(steps):
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
    assert values(loss)[0] < 1e-2
    assert values(model.weight)[0] == pytest.approx(2.0, abs=0.1)
    assert values(model.bias)[0] == pytest.approx(1.0, abs=0.3)
