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
use delta_nn::Parameter;
use delta_tensor::{Tensor, zeros_like};
pub use lion::LION;
pub use sgd::SGD;

pub(crate) use delta_nn as nn;

/// Behavior of optimizers
pub trait Optim {
    /// Updates the parameters according to the gradients.
    fn step(&mut self);

    /// Drops the gradients of all parameters (`grad()` becomes `None`).
    fn zero_grad(&self);

    /// changes the learning rate by gamma
    fn change_lr(&mut self, gamma: f64);
}

fn build_momentum(parameters: Vec<Parameter>) -> Vec<Tensor> {
    let mut out = vec![];
    for p in parameters {
        out.push(zeros_like(&p.detach()).requires_grad(false))
    }
    out
}
