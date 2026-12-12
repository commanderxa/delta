# delta-macros

Procedural macros for [DELTA](../../README.md).

- `#[derive(Module)]` (**work in progress, not wired into `delta-nn` yet**):
  implements `module_name()`, `parameters()` and `submodules()` for a struct.
  Fields of type `Parameter` are found automatically; mark sub-layers with
  `#[module]`. You still write `forward()` yourself.

```rust
#[derive(Module)]
struct Mlp {
    #[module] fc1: Linear,
    #[module] fc2: Linear,
}
```

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
