# TODO

Work deferred while splitting into crates and fixing autograd. Items being
worked on right now (Python `Linear` via Rust, reversed Python operators,
two-sided broadcasting, differentiable `cat`) are not listed here.

## Correctness

- [ ] `randn` draws from uniform `[0, 1)`; make it a real N(0, 1) (Box–Muller),
      and fix its doc comment.
- [x] Add a real `Op::Div` (`a / b` directly; backward `g / b` and `-g·a / b²`)
      instead of `a * b.pow(-1)`. Fixes the precision failures in
      `div_scalar_2d` / `div_scalar_3d`.
- [x] `tests::neg` compares whole tensors with the derived `PartialEq`, which
      also compares the graph. Compare `.item()` instead; consider removing
      `PartialEq` from `Tensor`.
- [x] `add_to_grad` adds in storage order, `sum_to_shape` returns logical order:
      gradients of non-contiguous views (e.g. `x.t()` used directly) are wrong.
- [x] `reshape` of an expanded tensor overwrites the shared storage of the
      original.
- [x] `ReLU` backward assigns (`*g = ...`) into the input's grad instead of
      adding, so a ReLU input used elsewhere too loses that gradient.
- [x] `SGD::step` ignores `maximize()` and always descends.
- [x] `Softmax` backward ignores the incoming gradient and only works for 1-D.
- [x] `CrossEntropyLoss::measure` is `todo!()` (log-softmax + pick target class).
- [ ] `F::one_hot`: `num_classes = -1` should infer `max(index) + 1` (now it
      takes the input's last dim size); reject negative / fractional / too
      large indices with a clear message (now cast with `as usize`); return a
      tensor with `requires_grad(false)`.
- [x] Move the log-softmax in `CrossEntropyLoss::measure` into
      `F::log_softmax(x, dim)`.
- [ ] `linalg::cross` still uses the old one-sided expand; `Op::Cross` backward
      is `todo!()`.
- [x] `Op::Exp` stores its input tensor; backward can use the output
      (`grad * output`) like `Sigmoid`, and the payload can go.

## Crate structure / API

- [x] Make `Tensor::inner` private again: give `Tensor` public `zero_grad()`
      (used by `delta-optim`).
- [ ] Move the forward code of `relu` / `sigmoid` / `softmax` into
      `delta-tensor` (`Tensor::relu`, ...); keep `nn::functional` as thin
      wrappers. Then `TensorData` and `Tensor::new` can be `pub(crate)` again.
- [x] `randn!` macro calls `delta_tensor::randn`; use `$crate::randn` so it
      works for users depending only on `delta`. (Moved to `src/macros.rs`.)
- [ ] `delta-tensor` contains `data` (marked TODO): move to `delta-data`.
- [x] Move root `examples/` into `crates/delta/examples/` (currently not built).
      Now built by `cargo build/test`; `delta` re-exports `tensor!`/`randn!`.
- [ ] `Linear::forward` cleanup: drop leftover `ones_shape` lines and the extra
      `Parameter` clone; doc comment still says "weights".
- [ ] Cargo manifest warnings: `workspace.package.name` / `readme`, missing
      `[lints] workspace = true` (`delta-nn`, `delta-macros`, `delta-py`),
      unused deps (`float8`, `half`, `num-traits`, `cudarc`, `pyo3` entry).
- [ ] Mark or fix `gradcheck::cat` until `cat` is differentiable.
- [ ] `min` / `max` with a `dim` return only the values. PyTorch's
      `torch.max(x, dim)` returns `(values, indices)` (and has `argmax` /
      `argmin`); add the indices once there are integer tensors (`i64`, see
      the dtype roadmap). Python's `Tensor.max(dim)` then returns a tuple.
- [x] Replace `IValue` in `Module::forward` (a TorchScript-style "any value":
      type errors only at runtime, unwrapping boilerplate, `ivalue!`) by
      splitting the trait (on its own branch, not `dtypes`):
      - `Module`: what every layer has (`module_name`, `parameters`,
        `submodules`); what optimizers, `zero_grad` and saving need.
      - `Forward: Module` with `fn forward(&self, x: &Tensor) -> Tensor`, for
        tensor-in/tensor-out layers; only these go into `Sequential`
        (`Box<dyn Forward>`).
      - Layers with several inputs/outputs (LSTM, attention) implement only
        `Module` and get a typed inherent `forward`, e.g.
        `fn forward(&self, x, state: Option<(Tensor, Tensor)>) -> (Tensor, (Tensor, Tensor))`.
        Putting one in `Sequential` is then a compile error.
      - Alternative considered: `Forward` with associated `Input`/`Output`
        types (generic over all layers, but `Sequential` must spell out
        `dyn Forward<Input = Tensor, Output = Tensor>` and multi-inputs become
        tuples). candle: `Module` is only `forward(&Tensor)`; Burn: no
        `forward` in `Module` at all.
      - `#[derive(Module)]` in `delta-macros` already generates the `Module`
        half: wire it into `delta-nn` (it is unused today) or drop it.
      - Migrate `Linear`, `optim_test.rs`, the `delta-macros` doc example;
        then remove `ivalue.rs` and `ivalue!`.

## Python bindings

- [x] `from delta import nn` returns the native `_delta.nn` (no `Linear`):
      `from ._delta import *` in `__init__.py` shadows the Python subpackages.
      `import delta.nn as nn` works. Import the subpackages explicitly in
      `delta/__init__.py` after the star import.
- [x] `Parameter.grad` is a method, `Tensor.grad` a property: add `#[getter]`.
- [x] Operator error messages all say `for +`.
- [x] `delta.optim` leaks `name` into its namespace.
- [x] Add `.venv` to `crates/delta-py/.gitignore`.
- [x] Turn the smoke test into `pytest` tests under `crates/delta-py/tests/`
      (`make py_test`). Known bugs live in `tests/test_known_issues.py` as
      strict `xfail`s: remove the marker when a fix makes one pass.
- [ ] Rust panics surface as `PanicException`; return `Result` for user errors
      (shape mismatch, ...) and map them to Python exceptions.
- [x] `CI.yml` lives in `crates/delta-py/.github/` (never runs); a root
      `.github/workflows/CI.yml` now exists, check it builds the wheels with
      `working-directory: crates/delta-py`.
- [ ] Later: NumPy interop (`numpy` crate) and DLPack (`__dlpack__`) for
      zero-copy exchange with PyTorch / JAX.
- [ ] Later: `Rc<RefCell<…>>` → `Arc<…>` so classes need not be `unsendable`
      (threads, free-threaded Python).

## CI / repository

- [ ] Decide whether to turn on Auto-fix for pull requests (Claude Code
      desktop app): when a CI check fails on a PR, Claude is woken up to fix
      it. Declined for #19 for now.
- [ ] GitHub auto-merge is off for the repo ("Allow auto-merge" in
      Settings); turn it on if merges should happen once CI is green.
- [ ] Re-enable PyPI publishing in `CI.yml` after renaming the package
      (see Naming): set both `if: false` back to the tag condition.
- [ ] Re-enable the clippy workflow (`gh workflow enable "rust-clippy analyze"`,
      disabled by GitHub for inactivity).
- [ ] Run `cargo fmt --all` once, then add `cargo fmt --all --check` to CI.
- [ ] Build the 15-wheel matrix in `CI.yml` only on tags / manual runs; the
      `python` job in `rust.yml` already checks every push.

## Roadmap (incremental, from master)

1. [x] Fix autograd + gradcheck.
2. [ ] Split into crates without behaviour change (in progress).
3. [ ] `Storage` enum behind `TensorData` (`Cpu(Vec<f64>)`); bring over views
       with offset / `contiguous` from `split`.
4. [ ] Dtypes: f32 + f64 only (decide enum-per-dtype vs generic `Tensor<T>`).
       Done on `dtypes`: `DType` enum + `StorageData` (bool, i8..i64, f8,
       f16, bf16, f32, f64), `Tensor::to` with autograd, `_with(dtype)`
       constructors, gradients in their tensor's dtype, Python bindings.
       Left (Stage C/D):
       - [ ] Ops still compute through the f64 layer and return
             `default_dtype()`: `from_op(Vec<f64>)` ignores the inputs'
             dtypes. Port kernels to `promote` -> `to()` -> a generic kernel
             on `NumElement`/`FloatElement`; start with `add`, then `matmul`.
       - [ ] `matmul` in particular: `f16 @ f32` returns F64 (PyTorch: F32),
             `i64 @ i64` returns F64 (PyTorch: I64), and `f32 @ f32` is
             computed in f64 (0.1·0.1 gives 0.0100000003, f32 math gives
             0.0100000007), so no speed/memory gain from small dtypes and
             results differ from PyTorch. `bool @ bool` runs (PyTorch
             refuses; a `NumElement` bound makes it a compile error).
             Gradients are already in each input's dtype. Port: promote,
             cast, generic `matmul_kernel<T: NumElement>`; its backward is
             two matmuls, so gradient dtypes follow for free.
       - [ ] `promote` must refuse f8 (`is_storage_only`,
             `PromoteError::NeedsExplicitCast`); today `i64 + f8 -> f8`.
       - [ ] f8 casts saturate (1000 -> 448); PyTorch's `.to()` gives NaN.
             Decide and test.
       - [ ] `i64` goes through f64: values above 2^53 lose precision.
       - [ ] Python `to_list()` / `.grad` return floats for int/bool tensors.
       - [ ] Stage D: switch `default_dtype()` to f32; gradcheck in f64.
5. [ ] Optional `delta-cuda` crate (raw buffers + kernels only), `Storage::Cuda`
       behind the `cuda` feature, `.to(device)`; gradcheck CUDA against CPU.
6. [ ] CUDA kernels: cuBLAS matmul (from `split` commit `625e4d1`), elementwise.
7. [ ] f16 / bf16 / f8, then Python dtype/device bindings.

## Documentation

- [ ] A docs website covering both APIs, hosted on GitHub Pages:
      - One site with a shared guide (install, tensors, autograd, dtypes,
        `Module`/`Forward`, training loop) where each example has a
        Rust / Python tab.
      - API reference for both: Python from the stubs (`.pyi`) and
        docstrings, Rust from rustdoc (`cargo doc --workspace --no-deps`,
        linked or embedded under `/rust/`; later docs.rs once published).
      - Candidates: MkDocs Material + `mkdocstrings` (Python API, tabs
        built in) with rustdoc served alongside; or Sphinx + `autodoc`
        (as Polars does); or mdBook for the guide (as PyO3 does) plus both
        references. Pick one generator, not two.
      - Build and deploy in CI on push to `master`; also build on PRs so
        broken docs fail CI. Run the guide's code blocks (Rust doctests /
        `pytest --doctest-glob`) so examples cannot drift like the old
        root `examples/` did.
      - Prerequisite: docstrings on the Python bindings (pyo3 `///` doc
        comments become `__doc__`) and up-to-date `.pyi` stubs (the root
        stub is still partly stale).

## Serialization / interop

- [ ] **safetensors**: save and load model weights with the
      [`safetensors`](https://crates.io/crates/safetensors) crate, the format
      Hugging Face uses.
      - Needs `Module::state_dict()` / `load_state_dict()` with named
        parameters (`"fc1.weight"`, `"fc1.bias"`), which `Module` lacks today.
      - Until dtypes exist: write f64, and on load convert f32/f16/bf16 to f64.
      - Expose it in Python as well (`delta.save` / `delta.load` or on `Module`).
      - Test: a round-trip, plus loading a file written by PyTorch's
        `safetensors.torch.save_file`.
- [ ] **ONNX export**: walk the autograd graph of one forward pass and emit an
      ONNX `ModelProto` (`MatMul`, `Add`, `Relu`, `Sigmoid`, `Softmax`, ...),
      using `prost` with the official `onnx.proto`.
      - Easiest after the op-struct refactor: each op struct maps itself to an
        ONNX node.
      - Test: run the exported model in `onnxruntime` from Python and compare
        the outputs with delta's.
- [ ] **ONNX import** (later, optional): build a delta model from an `.onnx`
      file. This needs an interpreter for every supported op, so start with
      export only.

## Naming

- [ ] `delta` is taken on crates.io and PyPI. Favourite replacement:
      **`digamma`** (lost Greek letter Ϝ; also the derivative of log-gamma).
      Free on both registries as of 2026-12-12. Recheck before publishing,
      including the subcrate names (`digamma-tensor`, ...). The import name can
      stay `delta` via `[lib] name = "delta"` if wanted.
