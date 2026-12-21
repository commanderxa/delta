pub mod adagrad;
pub mod adam;
pub mod adamw;
pub mod lion;
pub mod rmsprop;
pub mod sgd;

pub mod lr_scheduler;

// Short paths for algorithms
pub use adagrad::Adagrad;
pub use adam::Adam;
pub use adamw::AdamW;
pub use lion::LION;
pub use rmsprop::RMSProp;
pub use sgd::SGD;

use delta_nn::Parameter;
use delta_tensor::{Tensor, zeros_like};

pub(crate) use delta_nn as nn;

/// Behavior of optimizers
pub trait Optim {
    /// Updates the parameters according to the gradients.
    fn step(&mut self);

    /// Drops the gradients of all parameters (`grad()` becomes `None`).
    fn zero_grad(&self);

    /// Multiplies the learning rate by `gamma`.
    fn change_lr(&mut self, gamma: f64);
}

/// One zero tensor per parameter, with its shape and dtype: the starting
/// value of an optimizer's running state (Adam's `m` and `v`, Adagrad's sum
/// of squares, Lion's `m`). The state is plain data, never part of a graph.
fn build_momentum(parameters: &[Parameter]) -> Vec<Tensor> {
    parameters
        .iter()
        .map(|p| zeros_like(&p.detach()).requires_grad(false))
        .collect()
}
