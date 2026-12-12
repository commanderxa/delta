# delta-tensor

The core of [DELTA](../../README.md): the `Tensor` type and reverse-mode
autograd. Most users depend on the [`delta`](../delta) facade, which
re-exports this crate.

- n-dimensional, strided tensors (`f64`, CPU) with NumPy-style broadcasting
- creation: `tensor`, `zeros`, `ones`, `eye`, `arange`, `randn`, `uniform`, `*_like`
- shape ops: `reshape`, `view`, `transpose`/`t`, `expand`, `squeeze`, `unsqueeze`, `cat`
- math: `+ - * /`, `pow`, `exp`, `sum`, `mean`, `linalg::matmul`
- `backward()` computes gradients for every tensor in the graph

## Example

```rust
use delta_tensor::{linalg, tensor};

let a = tensor(&[1., 2., 3., 4.], &[2, 2]);
let b = tensor(&[10., 20.], &[2]);      // broadcast over rows

let y = linalg::matmul(a.clone(), a.t()) + b;
let loss = y.clone().pow(2).mean(None, false);
loss.backward();

println!("{:?}", a.grad());             // Some([93.0, 160.0, 135.0, 232.0])
```

## How autograd works

Every operation creates a node that remembers its inputs and the operation.
`backward()` sorts the graph topologically and walks it from the output back
to the leaves, applying each operation's local derivative and **adding** the
result into its inputs' gradients. Broadcast inputs get their gradient summed
back to their own shape.

Gradients are verified numerically (central differences) in
[`crates/delta/tests/gradcheck.rs`](../delta/tests/gradcheck.rs).

## Tests

```sh
cargo test -p delta-tensor
```

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
