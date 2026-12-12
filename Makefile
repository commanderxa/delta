py_develop:
	cd ./crates/delta-py && maturin develop --uv

py_release:
	cd ./crates/delta-py && maturin build --release
