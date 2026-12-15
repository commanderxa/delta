"""Known bugs, written as the behaviour we want.

These are `xfail(strict=True)`: once a bug is fixed the test starts passing,
pytest reports it as XPASS (a failure), and the test should move to the
regular test files.
"""

import pytest

import delta
import delta.nn.functional as F
from conftest import values
