<div align="center">
  <img src="assets/header.png" width="100%" alt="Project Header">
</div>

<h1 align="left">The <b>DELTA</b> Project</h1>

<div align="left">
   <a href="https://github.com/commanderxa/delta">
      <img src="https://img.shields.io/badge/Rust-1.100%2B-000000?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 1.100+">
   </a>
   <a href="https://github.com/commanderxa/delta/actions">
      <img src="https://img.shields.io/github/actions/workflow/status/commanderxa/delta/rust.yml?branch=master&style=for-the-badge&logo=githubactions&logoColor=white&label=Build" alt="Build">
   </a>
   <a href="https://github.com/commanderxa/delta/stargazers">
      <img src="https://img.shields.io/github/stars/commanderxa/delta?style=for-the-badge&logo=github&logoColor=white&label=Stars" alt="Stars">
   </a>
   <a href="https://github.com/commanderxa/delta/commits/master">
      <img src="https://img.shields.io/github/last-commit/commanderxa/delta?style=for-the-badge&logo=git&logoColor=white&label=Last%20Commit" alt="Last Commit">
   </a>
   <a href="https://github.com/commanderxa/delta/blob/master/LICENSE">
      <img src="https://img.shields.io/github/license/commanderxa/delta?style=for-the-badge&logo=opensourceinitiative&logoColor=white&label=License" alt="License">
   </a>
</div>

<br>

A deep-learning library written from scratch in pure Rust, with Python bindings.
It started from [`micrograd`](https://github.com/karpathy/micrograd) and grows
towards a small PyTorch: n-dimensional tensors, reverse-mode autograd, layers,
losses and optimizers.

> [!NOTE]
> DELTA is an early-stage learning project. The API changes often, everything
> runs on the CPU in `f64`, and it is not meant for production use.

## Features

- **Tensors**: n-dimensional, strided, with NumPy-style broadcasting;
  `reshape`, `view`, `transpose`, `expand`, `squeeze`/`unsqueeze`, `cat`,
  `sum`/`mean` along a dimension, `pow`, `exp`, `matmul`.
- **Autograd**: reverse-mode automatic differentiation over a dynamic graph,
  checked against finite differences in [`gradcheck`](crates/delta/tests/gradcheck.rs).
- **Neural networks**: `Linear`, `relu`, `sigmoid`, `softmax`, `MSELoss`, and a
  `Module` trait for your own layers.
- **Optimizers**: `SGD`, `Adagrad`, RMSprop, `Adam`, `AdamW` and Lion (`RMSProp`/`LION` in Rust, `RMSprop`/`Lion` in Python), with a multi-step learning-rate scheduler.
- **Python**: the same API from Python, built with [PyO3](https://pyo3.rs) and
  [maturin](https://www.maturin.rs).

## Quick start

### Rust

```rust
use delta::nn::{Forward, Linear, MSELoss, Module};
use delta::optim::{Optim, SGD};

fn main() {
    // learn y = 2x + 1
    let x = delta::tensor(&[1., 2., 3., 4.], &[4, 1]);
    let y = delta::tensor(&[3., 5., 7., 9.], &[4, 1]);

    let model = Linear::new(1, 1, true);
    let criterion = MSELoss::default();
    let mut optim = SGD::new(model.parameters(), 0.05);

    for _ in 0..500 {
        optim.zero_grad();
        let loss = criterion.measure(model.forward(&x), y.clone());
        loss.backward();
        optim.step();
    }
    println!("w = {:?}", model.weight.0.item()); // ≈ [2.0]
}
```

The crates are not on crates.io yet; depend on the repository instead:

```toml
[dependencies]
delta = { git = "https://github.com/commanderxa/delta" }
```

### Python

```python
import delta
import delta.nn as nn
import delta.optim as optim

x = delta.tensor([[1.0], [2.0], [3.0], [4.0]])
y = delta.tensor([[3.0], [5.0], [7.0], [9.0]])

model = nn.Linear(1, 1)
criterion = nn.MSELoss()
opt = optim.SGD(model.parameters(), lr=0.05)

for _ in range(500):
    opt.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    opt.step()

print(model.weight.data.item())  # ≈ [2.0]
```

See [`crates/delta-py`](crates/delta-py/README.md) for how to build and install it.

## Workspace

| Crate | Contents |
|---|---|
| [`delta`](crates/delta) | Facade that re-exports everything; start here. |
| [`delta-tensor`](crates/delta-tensor/README.md) | `Tensor`, autograd, linear algebra. |
| [`delta-nn`](crates/delta-nn/README.md) | Layers, activations, losses, `Module`. |
| [`delta-optim`](crates/delta-optim/README.md) | Optimizers and learning-rate schedulers. |
| [`delta-py`](crates/delta-py/README.md) | Python bindings. |
| [`delta-macros`](crates/delta-macros/README.md) | Procedural macros: `#[derive(Module)]` (used through `delta-nn`). |

## Development

Requires Rust 1.100+ (edition 2024).

```sh
cargo build --workspace
cargo test --workspace                  # all tests
cargo test -p delta --test gradcheck    # gradient checks only
```

Python bindings (needs [`uv`](https://docs.astral.sh/uv/) and `maturin`; details in [`crates/delta-py`](crates/delta-py/README.md)):

```sh
make py_develop     # build and install into the active virtualenv
make py_release     # build a wheel into target/wheels
make py_test        # build into crates/delta-py/.venv and run pytest
```

### Docker

One [`Dockerfile`](Dockerfile) with two images to use:

| Target | Contains | Use it to |
|---|---|---|
| `dev` | Rust, Python, uv, maturin; no source | work on delta in a reproducible environment |
| `runtime` | slim Python with the `delta` wheel installed; no Rust | run Python code that uses delta |

Development:

```sh
docker build --target dev -t delta:dev .
docker run --rm -it -v "$PWD":/workspace \
    -v delta-target:/opt/target -v delta-cargo:/usr/local/cargo/registry \
    delta:dev                              # then: cargo test --workspace, make py_test
```

Runtime:

```sh
docker build --target runtime -t delta .
docker run --rm -it delta                  # Python with `import delta`
```

With [Podman](https://podman.io) (no daemon to start), the commands are the
same with `podman` in place of `docker`. On SELinux systems (Fedora, RHEL)
add `:Z` to the source mount so the container may read it:

Development:

```sh
podman build --target dev -t delta:dev .
podman run --rm -it -v "$PWD":/workspace:Z \
    -v delta-target:/opt/target -v delta-cargo:/usr/local/cargo/registry \
    delta:dev
```

Runtime:

```
podman build --target runtime -t delta .
podman run --rm -it delta
```

The `dev` container keeps its build output and venv in `/opt` (the two
volumes keep them between runs), so it doesn't touch `target/` or the
`.venv` in your checkout. Rust users don't need an image: depend on the
crates with cargo.

## Roadmap

Planned next: views as proper graph nodes, gradients as tensors, a storage
layer with `f32`/`f64` and more dtypes, then a CUDA backend. Open work is
tracked in [TODO.md](TODO.md).

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
