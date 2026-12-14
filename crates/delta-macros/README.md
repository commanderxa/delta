# delta-macros

Procedural macros for [DELTA](../../README.md). Use them through `delta-nn`
(`use delta_nn::Module;` imports both the trait and the derive) or through
`delta::nn`.

- `#[derive(Module)]` implements `module_name()`, `parameters()` and
  `submodules()` for a struct:
  - fields holding parameters are found by type: `Parameter`,
    `Option<Parameter>`, `Vec<Parameter>`, `[Parameter; N]`;
  - submodules are marked `#[module]`: any `Module`, `Box<dyn Module>`,
    `Box<dyn Forward>`, and `Option` / `Vec` / arrays of those;
  - other fields are ignored;
  - `parameters()` is recursive: own parameters, then every submodule's.

  Running the module is not derived: implement `Forward`, or write a typed
  `forward` method for layers with other inputs or outputs.

```rust
use delta_nn::{Forward, Linear, Module, Parameter};

#[derive(Module)]
struct Mlp {
    #[module] fc1: Linear,
    #[module] fc2: Linear,
    scale: Parameter,
    dropout: f64, // ignored
}
```

A `proc-macro = true` crate can export only procedural macros, which is why
`tensor!` / `randn!` (declarative `macro_rules!`) live in `delta-tensor`.

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
