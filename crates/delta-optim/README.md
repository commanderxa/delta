# delta-optim

Optimizers for [DELTA](../../README.md).

- `SGD`: plain stochastic gradient descent, `maximize()`/`minimize()`
- `lr_scheduler::multistep_lr`: multiply the learning rate at given epochs
- traits `Optim` (`step`, `zero_grad`, `change_lr`) and `Scheduler`

```rust
use delta_optim::{Optim, SGD};

let optim = SGD::new(model.parameters(), 1e-2);
optim.zero_grad();
loss.backward();
optim.step();
```

## License

Apache License 2.0. See [LICENSE](../../LICENSE).
