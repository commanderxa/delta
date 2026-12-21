use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # Adagrad algorithm
#[derive(Clone)]
pub struct Adagrad {
    parameters: Vec<Parameter>,
    lr: f64,
    momentum: Vec<Tensor>,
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
        let momentum = build_momentum(parameters.clone());
        Self {
            parameters,
            lr,
            momentum,
            maximize: false,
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

impl Optim for Adagrad {
    fn step(&mut self) {
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };
            self.momentum[i] += grad.clone().pow(2.);
            let new_parameters = self.parameters[i].detach()
                + (d * self.lr) / (self.momentum[i].clone().sqrt() + self.epsilon) * grad;
            self.parameters[i].set_data(new_parameters.to_vec());
        }
    }

    fn zero_grad(&self) {
        for i in 0..self.parameters.len() {
            // drop the gradients, like PyTorch's default `set_to_none=True`
            self.parameters[i].zero_grad(true);
        }
    }

    fn change_lr(&mut self, gamma: f64) {
        self.lr *= gamma
    }
}
