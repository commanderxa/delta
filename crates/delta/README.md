# delta

The facade crate of [DELTA](../../README.md). It re-exports the workspace so
you need only one dependency:

| Path | From |
|---|---|
| `delta::Tensor`, `delta::tensor`, `delta::zeros`, ... | [`delta-tensor`](../delta-tensor/README.md) |
| `delta::linalg` | [`delta-tensor`](../delta-tensor/README.md) |
| `delta::nn` | [`delta-nn`](../delta-nn/README.md) |
| `delta::optim` | [`delta-optim`](../delta-optim/README.md) |

It also holds the cross-crate gradient checks in [`tests/gradcheck.rs`](tests/gradcheck.rs).

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
