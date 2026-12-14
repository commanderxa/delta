# delta-nn

Neural-network building blocks for [DELTA](../../README.md).

| | |
|---|---|
| Layers | `Linear` (weight `[in, out]`, optional bias, uniform ±1/√in init) |
| Activations (`functional`) | `relu`, `sigmoid`, `softmax` |
| Losses | `MSELoss` (`CrossEntropyLoss` is not implemented yet) |
| Traits | `Module` (`parameters`, `submodules`; derivable), `Forward` (tensor-in, tensor-out `forward`), `Parameter` |

```rust
use delta_nn::{Forward, Linear, Module, functional as F};

let layer = Linear::new(20, 10, true);
let x = delta_tensor::randn(&[2, 20]);
let y = F::relu(layer.forward(&x));    // shape [2, 10]
let params = layer.parameters();       // weight and bias, for an optimizer
```

Your own models derive `Module` and implement `Forward`:

```rust
use delta_nn::{Forward, Linear, Module, functional as F};
use delta_tensor::Tensor;

#[derive(Module)]
struct Mlp {
    #[module]
    fc1: Linear,
    #[module]
    fc2: Linear,
}

impl Forward for Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.fc2.forward(&F::relu(self.fc1.forward(x)))
    }
}
```

`Module` is what every layer has (name, parameters, submodules); `Forward`
is for layers that map one tensor to one tensor, so only those go into a
`Vec<Box<dyn Forward>>` chain. A layer with other inputs or outputs (e.g. an
LSTM with a state) derives `Module` and writes its own typed `forward`
method instead.

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
