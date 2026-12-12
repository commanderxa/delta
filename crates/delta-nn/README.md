# delta-nn

Neural-network building blocks for [DELTA](../../README.md).

| | |
|---|---|
| Layers | `Linear` (weight `[in, out]`, optional bias, uniform ±1/√in init) |
| Activations (`functional`) | `relu`, `sigmoid`, `softmax` |
| Losses | `MSELoss` (`CrossEntropyLoss` is not implemented yet) |
| Traits | `Module` (`forward`, `parameters`), `Parameter` |

```rust
use delta_nn::{Linear, Module, functional as F};

let layer = Linear::new(20, 10, true);
let x = delta_tensor::randn(&[2, 20]);
let y = F::relu(layer.call(x));        // shape [2, 10]
let params = layer.parameters();       // weight and bias, for an optimizer
```

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
