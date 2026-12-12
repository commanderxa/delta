pub mod lr_scheduler;
pub mod sgd;

// Short paths for algorithms
pub use sgd::SGD;

pub(crate) use delta_nn as nn;


/// Behavior of optimizers
pub trait Optim {
    /// Updates the parameters according to the gradients.
    fn step(&self);

    /// Drops the gradients of all parameters (`grad()` becomes `None`).
    fn zero_grad(&self);

    /// changes the learning rate by gamma
    fn change_lr(&mut self, gamma: f64);
}