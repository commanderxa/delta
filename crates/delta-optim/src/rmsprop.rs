use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # RMSProp algorithm
///
/// Like Adagrad, every element gets its own step size from its squared
/// gradients, but through a running *average* instead of a sum, so old
/// gradients are forgotten and the step does not shrink forever
/// (Hinton, Coursera lecture 6e, 2012):
///
/// ```text
/// v = β·v + (1-β)·g²
/// p = p - lr · g / (√v + ε)
/// ```
///
/// Same as PyTorch's `RMSprop` without momentum, centering or weight
/// decay; PyTorch calls `β` `alpha`. Its defaults are `lr = 1e-2` and
/// `alpha = 0.99`.
///
/// Unlike Adam there is no bias correction: `v` starts at 0, so the first
/// steps are large (the first one is `lr / √(1-β)`, 10·lr for β = 0.99).
#[derive(Clone)]
pub struct RMSProp {
    parameters: Vec<Parameter>,
    lr: f64,
    /// `β`: how much of the old average is kept each step.
    beta: f64,
    /// `v`: the running average of squared gradients, one per parameter.
    sq_avg: Vec<Tensor>,
    maximize: bool,
    epsilon: f64,
}

impl RMSProp {
    pub fn lr(&self) -> f64 {
        self.lr
    }

    pub fn is_maximize(&self) -> bool {
        self.maximize
    }

    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    pub fn new(parameters: Vec<Parameter>, lr: f64, beta: f64) -> Self {
        let sq_avg = build_momentum(&parameters);
        Self {
            parameters,
            lr,
            beta,
            sq_avg,
            maximize: false,
            // PyTorch's default for RMSprop (Adagrad's is 1e-10)
            epsilon: 1e-8,
        }
    }

    pub fn maximize(&mut self) {
        self.maximize = true;
    }

    pub fn minimize(&mut self) {
        self.maximize = false;
    }

    /// `+1` to climb the gradient (maximize), `-1` to descend it (minimize).
    fn direction(&self) -> f64 {
        if self.maximize { 1.0 } else { -1.0 }
    }
}

impl Optim for RMSProp {
    fn step(&mut self) {
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };
            // v = β·v + (1-β)·g²
            self.sq_avg[i] =
                self.beta * self.sq_avg[i].clone() + (1. - self.beta) * (grad.clone() * grad.clone());
            // p = p ∓ lr · g / (√v + ε)
            let new_parameters = self.parameters[i].detach()
                + (d * self.lr) * grad / (self.sq_avg[i].clone().sqrt() + self.epsilon);
            self.parameters[i].set_data(new_parameters.to_vec());
        }
    }

    fn zero_grad(&self) {
        // drop the gradients, like PyTorch's default `set_to_none=True`
        for p in &self.parameters {
            p.zero_grad(true);
        }
    }

    fn change_lr(&mut self, gamma: f64) {
        self.lr *= gamma
    }
}
