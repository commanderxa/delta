"""Known bugs, written as the behaviour we want.

These are `xfail(strict=True)`: once a bug is fixed the test starts passing,
pytest reports it as XPASS (a failure), and the marker should be removed.
"""

import subprocess
import sys

import pytest

import delta
import delta.nn as nn
import delta.nn.functional as F
import delta.optim as optim
from conftest import values


@pytest.mark.xfail(strict=True, reason="`from ._delta import *` shadows the nn subpackage")
def test_from_delta_import_nn():
    code = "from delta import nn; assert hasattr(nn, 'Linear')"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.xfail(strict=True, reason="Parameter.grad is a method, Tensor.grad a property")
def test_parameter_grad_is_property():
    assert isinstance(nn.Linear(2, 1).weight.grad, list)


@pytest.mark.xfail(strict=True, reason="0-d tensors panic (index out of bounds)")
def test_scalar_tensor():
    t = delta.tensor(3.0)
    assert t.shape == []
    assert values(t) == [3.0]
    repr(t)


@pytest.mark.xfail(strict=True, reason="softmax only supports the last dim of a >=2-D tensor")
def test_softmax_1d():
    out = values(F.softmax(delta.tensor([1.0, 1.0]), 0))
    assert out == pytest.approx([0.5, 0.5])


@pytest.mark.xfail(strict=True, reason="operator error messages all say `for +`")
def test_operator_error_message():
    with pytest.raises(TypeError, match="for -"):
        delta.tensor([1.0]) - "x"


@pytest.mark.xfail(strict=True, reason="SGD.step ignores maximize() and always descends")
def test_sgd_maximize_ascends():
    layer = nn.Linear(1, 1, bias=False)
    w = values(layer.weight)[0]
    opt = optim.SGD(layer.parameters(), lr=0.1)
    opt.maximize()
    layer(delta.tensor([[1.0]])).sum().backward()  # d/dw = 1
    opt.step()
    assert values(layer.weight)[0] == pytest.approx(w + 0.1)
