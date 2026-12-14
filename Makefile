py_develop:
	cd ./crates/delta-py && maturin develop --uv

# Python interpreter(s) to build wheels for, e.g. `make py_release PY=python3.12`
# or `PY="python3.11 python3.12"`; empty means maturin's default interpreter
PY ?=

py_release:
	cd ./crates/delta-py && maturin build --release $(foreach p,$(PY),-i $(p))

# build the bindings into crates/delta-py/.venv and run the Python tests
py_test:
	cd ./crates/delta-py && uv sync --no-install-project && uv run --no-sync maturin develop --uv && uv run --no-sync pytest
