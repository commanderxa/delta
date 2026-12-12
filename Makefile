py_develop:
	cd ./crates/delta-py && maturin develop --uv

py_release:
	cd ./crates/delta-py && maturin build --release

# build the bindings into crates/delta-py/.venv and run the Python tests
py_test:
	cd ./crates/delta-py && uv sync --no-install-project && uv run --no-sync maturin develop --uv && uv run --no-sync pytest
