"""Gradients through the Python API, checked by finite differences."""

import pytest

import delta
import delta.nn.functional as F
from conftest import gradcheck, values

A = [[1.0, -2.0, 0.5], [3.0, 1.5, -1.0]]
W = [[0.4, -0.3], [0.8, 0.2], [-0.6, 0.5]]


def test_grad_starts_as_none():
    # created by the first backward, like PyTorch
    x = delta.tensor([1.0, 2.0])
    assert x.grad is None
    (x * x).sum().backward()
    assert x.grad == pytest.approx([2.0, 4.0])


def test_simple_grad():
    x = delta.tensor([1.0, 2.0, 3.0])
    (x * x).sum().backward()
    assert x.grad == [2.0, 4.0, 6.0]


def test_backward_needs_scalar():
    with pytest.raises(BaseException):
        delta.tensor([1.0, 2.0]).backward()


def test_shared_input_accumulates():
    x = delta.tensor([3.0])
    (x * x + x).sum().backward()
    assert x.grad == [7.0]  # 2x + 1


@pytest.mark.parametrize(
    "f",
    [
        lambda a: a * a,
        lambda a: a + 2.0,
        lambda a: 1.0 - a,
        lambda a: a / 3.0,
        lambda a: 2.0 / (a + 5.0),
        lambda a: -a,
        lambda a: a.T,
        lambda a: a.T.reshape(6),
        lambda a: a.sum(0),
        lambda a: a.mean(1),
        lambda a: F.sigmoid(a),
        lambda a: F.relu(a),
    ],
    ids=["mul", "add", "rsub", "div", "rdiv", "neg", "T", "T_reshape", "sum0", "mean1", "sigmoid", "relu"],
)
def test_unary(f):
    gradcheck(f, A)


@pytest.mark.parametrize(
    "f, b",
    [
        (lambda a, b: a + b, [10.0, 20.0, 30.0]),
        (lambda a, b: a * b, [[2.0], [-1.0]]),
        (lambda a, b: a / b, [2.0, -4.0, 0.5]),
        (lambda a, b: a - b, A),
        (lambda a, b: a @ b, W),
        (lambda a, b: delta.cat([a, b], 1), [[7.0], [8.0]]),
    ],
    ids=["add_broadcast", "mul_broadcast", "div_broadcast", "sub", "matmul", "cat"],
)
def test_binary(f, b):
    gradcheck(f, A, b)


def test_two_layer_mlp():
    gradcheck(lambda x, w1, w2: F.relu(x @ w1) @ w2, A, W, [[1.1], [-0.7]])


def test_transpose_gradient_lands_in_input_layout():
    x = delta.tensor([[1.0, 2.0], [3.0, 4.0]])
    weights = delta.tensor([[1.0, 10.0], [100.0, 1000.0]])
    (x.T * weights).sum().backward()
    # x.T[i][j] = x[j][i], so x[j][i] gets weights[i][j]
    assert x.grad == [1.0, 100.0, 10.0, 1000.0]


def test_log_gradient():
    gradcheck(lambda x: x.log(), [[0.5, 1.0], [2.0, 3.0]])
    gradcheck(lambda x: x.log2() + x.log10(), [[0.5, 1.0], [2.0, 3.0]])


def test_max_min_gradient_whole_tensor():
    # the gradient goes to the extreme element; ties share it
    x = delta.tensor([1.0, 3.0, 2.0])
    x.max().backward()
    assert x.grad == [0.0, 1.0, 0.0]
    x = delta.tensor([3.0, 1.0, 3.0])
    x.max().backward()
    assert x.grad == [0.5, 0.0, 0.5]
    x = delta.tensor([1.0, 3.0, 2.0])
    x.min().backward()
    assert x.grad == [1.0, 0.0, 0.0]


def test_max_min_gradient_along_dim():
    # one extreme per row of [[3, -1, 4], [1, 5, -9]]: max 4 and 5, min -1 and -9
    x = delta.tensor([[3.0, -1.0, 4.0], [1.0, 5.0, -9.0]])
    x.max(1).sum().backward()
    assert x.grad == [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    x = delta.tensor([[3.0, -1.0, 4.0], [1.0, 5.0, -9.0]])
    x.min(-1).sum().backward()
    assert x.grad == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    gradcheck(lambda x: x.max(0), [[3.0, -1.0, 4.0], [1.0, 5.0, -9.0]])
