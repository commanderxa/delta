use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # LION algorithm
#[derive(Clone)]
pub struct LION {
    parameters: Vec<Parameter>,
    m: Vec<Tensor>,
    lr: f64,
    beta: f64,
    maximize: bool,
}

impl LION {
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
        let m = build_momentum(parameters.clone());
        Self {
            parameters,
            m,
            lr,
            beta,
            maximize: false,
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

impl Optim for LION {
    fn step(&mut self) {
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };

            self.m[i] = self.beta * self.m[i].clone() + (1. - self.beta) * grad;

            let new_parameters: Tensor =
                self.parameters[i].detach() + d * self.lr * self.m[i].sign();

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
