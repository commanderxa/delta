# delta-optim

Optimizers for [DELTA](../../README.md).

- `SGD`: plain stochastic gradient descent
- `Adagrad`: per-element step sizes from the sum of squared gradients
- `RMSProp`: like Adagrad, but with a running average, so steps do not
  shrink forever
- `Adam` / `AdamW`: momentum + per-element step sizes; `AdamW` adds
  decoupled weight decay
- `LION`: sign of a momentum, every element moves by `lr`
- all of them have `maximize()`/`minimize()` and skip parameters without a
  gradient
- `lr_scheduler::multistep_lr`: multiply the learning rate at given epochs
- traits `Optim` (`step`, `zero_grad`, `change_lr`) and `Scheduler`

```rust
use delta_optim::{Optim, SGD};

let mut optim = SGD::new(model.parameters(), 1e-2);
optim.zero_grad();
loss.backward();
optim.step();
```

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
