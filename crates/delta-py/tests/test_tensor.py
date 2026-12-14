"""Tensor creation, shape handling and forward values."""

import math

import pytest

import delta
from conftest import values

M23 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


# ---- creation ---------------------------------------------------------------


def test_tensor_from_nested_lists():
    t = delta.tensor(M23)
    assert t.shape == [2, 3]
    assert t.ndim == 2
    assert t.numel == 6
    assert values(t) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_tensor_accepts_ints_and_tuples():
    assert values(delta.tensor([1, 2])) == [1.0, 2.0]
    assert delta.tensor(((1, 2), (3, 4))).shape == [2, 2]


def test_tensor_rejects_ragged_lists():
    with pytest.raises(ValueError, match="ragged"):
        delta.tensor([[1.0], [1.0, 2.0]])


def test_tensor_rejects_non_numbers():
    with pytest.raises(TypeError):
        delta.tensor("abc")


def test_zeros_ones():
    assert values(delta.zeros([2, 2])) == [0.0] * 4
    assert values(delta.ones([3])) == [1.0] * 3
    t = delta.tensor(M23)
    assert delta.zeros_like(t).shape == [2, 3]
    assert values(delta.ones_like(t)) == [1.0] * 6


def test_eye():
    assert values(delta.eye(3)) == [1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_arange():
    assert values(delta.arange(0.0, 5.0, 1.0)) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert values(delta.arange(1.0, 0.0, -0.25)) == [1.0, 0.75, 0.5, 0.25]


def test_randn_shape_and_range():
    t = delta.randn([10, 10])
    assert t.shape == [10, 10]
    assert all(0.0 <= v < 1.0 for v in values(t))  # uniform for now


# ---- shape ops ----------------------------------------------------------------


def test_transpose():
    t = delta.tensor(M23).T
    assert t.shape == [3, 2]
    assert values(t) == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]


def test_transpose_shares_storage_and_keeps_original():
    t = delta.tensor(M23)
    tt = t.T
    assert tt.storage() == t.storage()  # a view, not a copy
    assert t.shape == [2, 3]  # the original is not transposed


@pytest.mark.parametrize(
    "args, shape",
    [((3, 2), [3, 2]), (((3, 2),), [3, 2]), (([6],), [6]), ((-1, 2), [3, 2]), ((6,), [6])],
)
def test_reshape_forms(args, shape):
    t = delta.tensor(M23).reshape(*args)
    assert t.shape == shape
    assert values(t) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_reshape_of_transpose_keeps_logical_order():
    t = delta.tensor(M23).T.reshape(6)
    assert values(t) == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]


@pytest.mark.parametrize("shape", [(4,), (-1, 4), (-1, -1)])
def test_reshape_invalid(shape):
    with pytest.raises(ValueError):
        delta.tensor(M23).reshape(*shape)


def test_squeeze():
    t = delta.zeros([2, 1, 3, 1])
    assert t.squeeze().shape == [2, 3]
    assert t.squeeze([1]).shape == [2, 3, 1]
    assert t.squeeze([0]).shape == [2, 1, 3, 1]  # size 2: left alone


def test_cat():
    a = delta.tensor(M23)
    assert delta.cat([a, a], 0).shape == [4, 3]
    b = delta.Tensor.cat([a, a], 1)
    assert b.shape == [2, 6]
    assert values(b)[:6] == [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]


# ---- reductions -----------------------------------------------------------------


def test_sum():
    t = delta.tensor(M23)
    assert values(t.sum()) == [21.0]
    assert values(t.sum(0)) == [5.0, 7.0, 9.0]
    assert values(t.sum(1)) == [6.0, 15.0]
    assert t.sum(1, keepdim=True).shape == [2, 1]
    assert values(delta.sum(t, 1, False)) == [6.0, 15.0]


def test_mean():
    t = delta.tensor(M23)
    assert values(t.mean()) == [3.5]
    assert values(t.mean(0)) == [2.5, 3.5, 4.5]
    assert t.mean(0, keepdim=True).shape == [1, 3]


def test_negative_dim():
    # like PyTorch: -1 is the last dim, -2 the one before
    t = delta.tensor(M23)
    assert values(t.sum(-1)) == [6.0, 15.0]
    assert values(t.sum(-2)) == [5.0, 7.0, 9.0]
    assert values(t.mean(dim=-1)) == [2.0, 5.0]
    assert t.sum(-1, keepdim=True).shape == [2, 1]
    assert values(delta.sum(t, -1, False)) == [6.0, 15.0]
    assert delta.cat([t, t], -1).shape == [2, 6]
    with pytest.raises(BaseException, match="out of range"):
        t.sum(-3)


# ---- arithmetic -----------------------------------------------------------------


@pytest.mark.parametrize(
    "op, expected",
    [
        (lambda t: t + 1, [2.0, 3.0, 5.0]),
        (lambda t: 1 + t, [2.0, 3.0, 5.0]),
        (lambda t: t - 1, [0.0, 1.0, 3.0]),
        (lambda t: 1 - t, [0.0, -1.0, -3.0]),
        (lambda t: t * 2, [2.0, 4.0, 8.0]),
        (lambda t: 2 * t, [2.0, 4.0, 8.0]),
        (lambda t: t / 2, [0.5, 1.0, 2.0]),
        (lambda t: 2 / t, [2.0, 1.0, 0.5]),
        (lambda t: -t, [-1.0, -2.0, -4.0]),
    ],
)
def test_scalar_ops(op, expected):
    t = delta.tensor([1.0, 2.0, 4.0])
    assert values(op(t)) == pytest.approx(expected)
    assert values(t) == [1.0, 2.0, 4.0]  # inputs are never modified


def test_tensor_ops():
    a = delta.tensor([1.0, 2.0, 4.0])
    b = delta.tensor([4.0, 2.0, 1.0])
    assert values(a + b) == [5.0, 4.0, 5.0]
    assert values(a - b) == [-3.0, 0.0, 3.0]
    assert values(a * b) == [4.0, 4.0, 4.0]
    assert values(a / b) == [0.25, 1.0, 4.0]


def test_broadcasting():
    a = delta.tensor(M23)
    row = delta.tensor([10.0, 20.0, 30.0])
    col = delta.tensor([[100.0], [200.0]])
    assert values(a + row) == [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
    assert (a + col).shape == [2, 3]
    assert (row + col).shape == [2, 3]  # both sides stretched


def test_broadcasting_incompatible():
    with pytest.raises(BaseException):  # Rust panic -> PanicException
        delta.tensor([1.0, 2.0]) + delta.tensor([1.0, 2.0, 3.0])


@pytest.mark.parametrize("op", ["+", "-", "/"])
def test_unsupported_operand(op):
    # Python's own message, as for `1 + "x"`, with the right operator
    t = delta.tensor([1.0])
    expected = f"unsupported operand type(s) for {op}: 'delta.Tensor' and 'str'"
    with pytest.raises(TypeError) as err:
        eval(f"t {op} 'x'")
    assert str(err.value) == expected
    with pytest.raises(TypeError):
        eval(f"'x' {op} t")


def test_unsupported_operand_mul():
    # `str` handles `*` itself (repetition), so Python reports str's error
    with pytest.raises(TypeError):
        delta.tensor([1.0]) * "x"
    with pytest.raises(TypeError):
        delta.tensor([1.0]) * [1.0]


def test_matmul():
    a = delta.tensor(M23)
    b = delta.tensor([[1.0], [0.0], [-1.0]])
    c = a @ b
    assert c.shape == [2, 1]
    assert values(c) == [-2.0, -2.0]
    assert values(delta.matmul(a, b)) == [-2.0, -2.0]


def test_repr():
    assert repr(delta.tensor(M23)).startswith("tensor([[1., 2., 3.],")


# ---- 0-D tensors ----------------------------------------------------------------


def test_scalar_tensor():
    t = delta.tensor(3.0)
    assert t.shape == []
    assert t.ndim == 0
    assert t.numel == 1
    assert values(t) == [3.0]
    assert repr(t) == "tensor(3., requires_grad=True)"


def test_repr_like_pytorch():
    t = delta.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert repr(t) == "tensor([[1., 2.],\n        [3., 4.]], requires_grad=True)"
    assert str(t) == repr(t)


def test_repr_shows_non_default_dtype():
    t = delta.tensor([0.5, 2.0], dtype=delta.float32)
    assert repr(t) == "tensor([0.5000, 2.0000], dtype=delta.float32, requires_grad=True)"
    # int64 and bool are never shown, as in PyTorch
    assert repr(delta.tensor([1, 2], dtype=delta.int64)) == "tensor([1, 2], requires_grad=True)"
    assert repr(delta.tensor([1, 0], dtype=delta.bool)) == "tensor([ True, False], requires_grad=True)"


def test_repr_shows_grad_fn_for_op_results():
    x = delta.tensor([1.0, 2.0])
    assert repr(x * 2.0) == "tensor([2., 4.], grad_fn=<MulBackward>)"


def test_scalar_broadcast_backward():
    s = delta.tensor(3.0)
    v = delta.tensor([1.0, 2.0])
    ((s + v) * 2.0).sum().backward()
    assert s.grad == [4.0]
    assert v.grad == [2.0, 2.0]


MINMAX = [[3.0, -1.0, 4.0], [1.0, 5.0, -9.0]]


def test_min_max():
    t = delta.tensor(MINMAX)
    # whole tensor: a 0-D result, like torch.max(t)
    assert t.max().shape == []
    assert values(t.max()) == [5.0]
    assert values(t.min()) == [-9.0]
    assert values(t.max(0)) == [3.0, 5.0, 4.0]
    assert values(t.min(dim=-1)) == [-1.0, -9.0]
    assert t.max(1, keepdim=True).shape == [2, 1]
    assert values(delta.max(t, 1)) == [4.0, 5.0]
    assert values(delta.min(t)) == [-9.0]


def test_log_exp():
    x = delta.tensor([1.0, math.e])
    assert values(x.log()) == pytest.approx([0.0, 1.0])
    assert values(delta.log(x)) == pytest.approx([0.0, 1.0])
    assert values(delta.tensor([1.0, 8.0]).log2()) == [0.0, 3.0]
    assert values(delta.tensor([1.0, 1000.0]).log10()) == [0.0, 3.0]
    y = delta.tensor([0.5, -1.0, 2.0])
    assert values(y.exp().log()) == pytest.approx(values(y))
    assert values(delta.exp(y)) == pytest.approx([math.exp(v) for v in values(y)])


def test_pow():
    x = delta.tensor([1.0, -2.0, 3.0])
    assert values(x.pow(2)) == [1.0, 4.0, 9.0]
    assert values(x**3) == [1.0, -8.0, 27.0]
    assert values(delta.pow(x, -1)) == pytest.approx([1.0, -0.5, 1 / 3])
