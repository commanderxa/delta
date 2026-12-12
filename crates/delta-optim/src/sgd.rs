use crate::nn::Parameter;

use super::Optim;

/// # SGD algorithm
///
/// Stochastic Gradient Descent for updating model parameters.
///
/// It has:
/// - parameters of the model
/// - learning rate
#[derive(Clone)]
pub struct SGD {
    parameters: Vec<Parameter>,
    lr: f64,
    maximize: bool,
}

impl SGD {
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
        Self {
            parameters,
            lr,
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

impl Optim for SGD {
    fn step(&self) {
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };
            let data: Vec<f64> = grad
                .to_vec()
                .iter()
                .zip(self.parameters[i].to_vec())
                .map(|(a, b)| {
                    // w_i = w_(i-1) ± lr * grad   (- to minimize, + to maximize)
                    // b = w(i-1)
                    // a = grad
                    b + d * self.lr * a
                })
                .collect();
            self.parameters[i].set_data(data);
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
