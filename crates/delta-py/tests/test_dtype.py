"""Dtypes: constants, constructors with dtype=, Tensor.to and gradient dtypes."""

import pytest

import delta
from conftest import values

FLOATS = [delta.float8_e4m3fn, delta.float16, delta.bfloat16, delta.float32, delta.float64]
INTS = [delta.int8, delta.int16, delta.int32, delta.int64]


# ---- the dtype objects ------------------------------------------------------


def test_dtype_repr_and_aliases():
    assert repr(delta.float32) == "delta.float32"
    assert repr(delta.bfloat16) == "delta.bfloat16"
    assert delta.half == delta.float16
    assert delta.float == delta.float32
    assert delta.double == delta.float64


def test_dtype_equality_and_hash():
    assert delta.float32 != delta.float64
    assert len({delta.float32, delta.float, delta.float64}) == 2


def test_dtype_itemsize():
    sizes = [d.itemsize for d in FLOATS]
    assert sizes == [1, 2, 2, 4, 8]
    assert all(d.is_floating_point for d in FLOATS)


def test_default_dtype():
    assert delta.tensor([1.0]).dtype == delta.get_default_dtype()


# ---- constructors -----------------------------------------------------------


@pytest.mark.parametrize("dt", FLOATS)
def test_constructors_take_dtype(dt):
    assert delta.tensor([1.0, 2.0], dtype=dt).dtype == dt
    assert delta.zeros([2, 3], dtype=dt).dtype == dt
    assert delta.ones([2], dtype=dt).dtype == dt
    assert delta.randn([4], dtype=dt).dtype == dt
    assert delta.uniform([4], dtype=dt).dtype == dt
    assert delta.eye(2, dtype=dt).dtype == dt
    assert delta.arange(0.0, 3.0, 1.0, dtype=dt).dtype == dt


def test_constructors_keep_their_values():
    assert values(delta.ones([3], dtype=delta.bfloat16)) == [1.0] * 3
    assert values(delta.eye(2, dtype=delta.float16)) == [1.0, 0.0, 0.0, 1.0]


def test_dtype_is_keyword_only():
    with pytest.raises(TypeError):
        delta.zeros([2], delta.float32)


def test_like_constructors_follow_the_input():
    x = delta.tensor([1.0, 2.0], dtype=delta.float16)
    assert delta.zeros_like(x).dtype == delta.float16
    assert delta.ones_like(x).dtype == delta.float16
    assert delta.zeros_like(x, dtype=delta.float64).dtype == delta.float64


def test_uniform_range():
    t = delta.uniform([100], -2.0, 3.0)
    assert all(-2.0 <= v < 3.0 for v in values(t))


def test_tensor_rejects_a_non_dtype():
    with pytest.raises(TypeError):
        delta.tensor([1.0], dtype="float32")


# ---- Tensor.to --------------------------------------------------------------


def test_to_changes_the_dtype_and_rounds():
    x = delta.tensor([0.1])
    y = x.to(delta.float32)
    assert y.dtype == delta.float32
    assert values(y)[0] != 0.1
    assert values(y)[0] == pytest.approx(0.1, abs=1e-8)
    assert values(delta.tensor([1.0001]).to(delta.float16)) == [1.0]


def test_to_a_view_uses_its_logical_order():
    x = delta.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert values(x.T.to(delta.float32)) == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]


def test_grad_flows_through_to():
    x = delta.tensor([1.0, 2.0])
    (x.to(delta.float16) * 3.0).sum().backward()
    assert x.grad == [3.0, 3.0]


# ---- gradient dtype ---------------------------------------------------------


def test_grad_is_rounded_to_the_tensor_dtype():
    x = delta.ones([1], dtype=delta.float16)
    (x * (1.0 / 3.0)).sum().backward()
    g = x.grad[0]
    assert g != 1.0 / 3.0
    assert g == pytest.approx(1.0 / 3.0, abs=1e-3)


# ---- integer and bool dtypes ------------------------------------------------


def test_int_and_bool_constants():
    assert repr(delta.int64) == "delta.int64"
    assert repr(delta.bool) == "delta.bool"
    assert [d.itemsize for d in INTS] == [1, 2, 4, 8]
    assert delta.bool.itemsize == 1
    assert not any(d.is_floating_point for d in INTS + [delta.bool])


def test_int_aliases():
    assert delta.short == delta.int16
    assert delta.int == delta.int32
    assert delta.long == delta.int64


@pytest.mark.parametrize("dt", INTS + [delta.bool])
def test_constructors_take_int_and_bool_dtypes(dt):
    assert delta.zeros([2], dtype=dt).dtype == dt
    assert delta.ones([2], dtype=dt).dtype == dt
    assert delta.tensor([1, 0], dtype=dt).dtype == dt


def test_to_int_truncates_and_saturates():
    x = delta.tensor([1.7, -1.7, 1000.0, float("nan")])
    assert values(x.to(delta.int8)) == [1.0, -1.0, 127.0, 0.0]


def test_to_bool_is_nonzero():
    x = delta.tensor([0.0, 2.0, -0.5, float("nan")])
    assert values(x.to(delta.bool)) == [0.0, 1.0, 1.0, 1.0]


def test_arange_int64():
    t = delta.arange(0.0, 4.0, 1.0, dtype=delta.long)
    assert t.dtype == delta.int64
    assert values(t) == [0.0, 1.0, 2.0, 3.0]
