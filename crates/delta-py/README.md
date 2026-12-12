# delta-py

Python bindings for [DELTA](../../README.md), built with
[PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs). The package is
called `delta` and mirrors the PyTorch API.

## Build

Requires Rust 1.100+, Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).
Run from the repository root:

```sh
cd crates/delta-py && uv sync --no-install-project && cd -   # .venv with maturin + pytest
source crates/delta-py/.venv/bin/activate
make py_develop                         # build and install into the venv
```

To build a wheel instead, run `make py_release` and install it into another
project:

```sh
uv pip install --force-reinstall target/wheels/delta-*.whl
```

`--force-reinstall` matters: every build has version `0.1.0`, so without it
pip keeps the old wheel. Restart Jupyter kernels after reinstalling.

## Tests

```sh
make py_test        # from the repository root
```

This creates `crates/delta-py/.venv` with the dev dependencies (`maturin`,
`pytest`), builds the bindings into it, and runs `pytest` on `tests/`.
Known bugs are in `tests/test_known_issues.py` as strict `xfail`s: when a fix
makes one pass, pytest reports `XPASS` and the marker should be removed.

## Usage

```python
import delta
import delta.nn as nn
import delta.optim as optim
import delta.nn.functional as F

x = delta.tensor([[1.0, 2.0], [3.0, 4.0]])
model = nn.Linear(2, 1)
loss = nn.MSELoss()(F.sigmoid(model(x)), delta.zeros([2, 1]))
loss.backward()
print(model.weight.grad())  # a method for now; will become a property
```

Import submodules as `import delta.nn as nn`; `from delta import nn`
currently returns the raw native module, which lacks `Linear`.

## Layout

- `src/`: the Rust side; each Rust module registers a Python submodule
- `python/delta/`: the Python side; pure-Python wrappers (`nn.Module`,
  `nn.Linear`) and `.pyi` type stubs

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
