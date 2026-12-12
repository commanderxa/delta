"""Known bugs, written as the behaviour we want.

These are `xfail(strict=True)`: once a bug is fixed the test starts passing,
pytest reports it as XPASS (a failure), and the test should move to the
regular test files.
"""

import pytest

import delta
import delta.nn.functional as F
from conftest import values


@pytest.mark.xfail(strict=True, reason="softmax only supports the last dim of a >=2-D tensor")
def test_softmax_1d():
    out = values(F.softmax(delta.tensor([1.0, 1.0]), 0))
    assert out == pytest.approx([0.5, 0.5])
