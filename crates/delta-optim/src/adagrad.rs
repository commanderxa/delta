use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # Adagrad algorithm
///
/// Each element gets its own learning rate, which shrinks as that element
/// keeps receiving large gradients (Duchi et al., 2011):
///
/// ```text
/// s = s + g²
/// p = p - lr · g / (√s + ε)
/// ```
///
/// Same as PyTorch's `Adagrad` with `lr_decay = 0`, `weight_decay = 0`,
/// `initial_accumulator_value = 0` and `eps = 1e-10`.
#[derive(Clone)]
pub struct Adagrad {
    parameters: Vec<Parameter>,
    lr: f64,
    /// `s`: the running sum of squared gradients, one per parameter.
    sum_sq: Vec<Tensor>,
    maximize: bool,
    epsilon: f64,
}

impl Adagrad {
    pub fn lr(&self) -> f64 {
        self.lr
    }

    pub fn is_maximize(&self) -> bool {
        self.maximize
    }

    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    pub fn new(parameters: Vec<Parameter>, lr: f64) -> Self {
        let sum_sq = build_momentum(&parameters);
        Self {
            parameters,
            lr,
            sum_sq,
            maximize: false,
            epsilon: 1e-10,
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

impl Optim for Adagrad {
    fn step(&mut self) {
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };
            // s = s + g²
            self.sum_sq[i] += grad.clone() * grad.clone();
            // p = p ∓ lr · g / (√s + ε)
            let new_parameters = self.parameters[i].detach()
                + (d * self.lr) * grad / (self.sum_sq[i].clone().sqrt() + self.epsilon);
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
