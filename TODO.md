# TODO

Work deferred while splitting into crates and fixing autograd. Items being
worked on right now (Python `Linear` via Rust, reversed Python operators,
two-sided broadcasting, differentiable `cat`) are not listed here.

## Correctness

- [ ] `randn` draws from uniform `[0, 1)`; make it a real N(0, 1) (Box–Muller),
      and fix its doc comment.
- [ ] Add a real `Op::Div` (`a / b` directly; backward `g / b` and `-g·a / b²`)
      instead of `a * b.pow(-1)`. Fixes the precision failures in
      `div_scalar_2d` / `div_scalar_3d`.
- [ ] `tests::neg` compares whole tensors with the derived `PartialEq`, which
      also compares the graph. Compare `.item()` instead; consider removing
      `PartialEq` from `Tensor`.
- [ ] `add_to_grad` adds in storage order, `sum_to_shape` returns logical order:
      gradients of non-contiguous views (e.g. `x.t()` used directly) are wrong.
- [ ] `reshape` of an expanded tensor overwrites the shared storage of the
      original.
- [ ] `Softmax` backward ignores the incoming gradient and only works for 1-D.
- [ ] `CrossEntropyLoss::measure` is `todo!()` (log-softmax + pick target class).
- [ ] `linalg::cross` still uses the old one-sided expand; `Op::Cross` backward
      is `todo!()`.
- [ ] `Op::Exp` stores its input tensor; backward can use the output
      (`grad * output`) like `Sigmoid`, and the payload can go.

## Crate structure / API

- [ ] Make `Tensor::inner` private again: give `Tensor` public `zero_grad()`
      (used by `delta-optim`).
- [ ] Move the forward code of `relu` / `sigmoid` / `softmax` into
      `delta-tensor` (`Tensor::relu`, ...); keep `nn::functional` as thin
      wrappers. Then `TensorData` and `Tensor::new` can be `pub(crate)` again.
- [ ] `randn!` macro calls `delta_tensor::randn`; use `$crate::randn` so it
      works for users depending only on `delta`.
- [ ] `delta-tensor` contains `data` (marked TODO): move to `delta-data`.
- [ ] Move root `examples/` into `crates/delta/examples/` (currently not built).
- [ ] `Linear::forward` cleanup: drop leftover `ones_shape` lines and the extra
      `Parameter` clone; doc comment still says "weights".
- [ ] Cargo manifest warnings: `workspace.package.name` / `readme`, missing
      `[lints] workspace = true` (`delta-nn`, `delta-macros`, `delta-py`),
      unused deps (`float8`, `half`, `num-traits`, `cudarc`, `pyo3` entry).
- [ ] Mark or fix `gradcheck::cat` until `cat` is differentiable.

## Python bindings

- [ ] `Parameter.grad` is a method, `Tensor.grad` a property: add `#[getter]`.
- [ ] Operator error messages all say `for +`.
- [ ] `delta.optim` leaks `name` into its namespace.
- [ ] Add `.venv` to `crates/delta-py/.gitignore`.
- [ ] Turn the smoke test into `pytest` tests under `crates/delta-py/tests/`.
- [ ] Rust panics surface as `PanicException`; return `Result` for user errors
      (shape mismatch, ...) and map them to Python exceptions.
- [ ] `CI.yml` lives in `crates/delta-py/.github/` (never runs); a root
      `.github/workflows/CI.yml` now exists, check it builds the wheels with
      `working-directory: crates/delta-py`.
- [ ] Later: NumPy interop (`numpy` crate) and DLPack (`__dlpack__`) for
      zero-copy exchange with PyTorch / JAX.
- [ ] Later: `Rc<RefCell<…>>` → `Arc<…>` so classes need not be `unsendable`
      (threads, free-threaded Python).

## Roadmap (incremental, from master)

1. [x] Fix autograd + gradcheck.
2. [ ] Split into crates without behaviour change (in progress).
3. [ ] `Storage` enum behind `TensorData` (`Cpu(Vec<f64>)`); bring over views
       with offset / `contiguous` from `split`.
4. [ ] Dtypes: f32 + f64 only (decide enum-per-dtype vs generic `Tensor<T>`).
5. [ ] Optional `delta-cuda` crate (raw buffers + kernels only), `Storage::Cuda`
       behind the `cuda` feature, `.to(device)`; gradcheck CUDA against CPU.
6. [ ] CUDA kernels: cuBLAS matmul (from `split` commit `625e4d1`), elementwise.
7. [ ] f16 / bf16 / f8, then Python dtype/device bindings.
