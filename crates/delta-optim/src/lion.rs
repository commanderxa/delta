use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # Lion algorithm
///
/// "EvoLved Sign Momentum" (Chen et al., 2023). Every element moves by
/// exactly `lr` per step; only the direction comes from the gradient:
///
/// ```text
/// c = β1·m + (1-β1)·g          // the direction of this step
/// p = p - lr · sign(c)
/// m = β2·m + (1-β2)·g          // the momentum, kept with β2
/// ```
///
/// Two betas: β1 mixes in more of the fresh gradient for this step, β2
/// keeps a longer memory. The paper's defaults are `(0.9, 0.99)`, with an
/// `lr` 3-10x smaller than Adam's (the steps are larger, ±lr each).
///
/// `sign` is used on plain data here, outside any graph, so its zero
/// gradient does not matter.
#[derive(Clone)]
pub struct LION {
    parameters: Vec<Parameter>,
    /// Momentum: running mean of the gradients (with β2).
    m: Vec<Tensor>,
    lr: f64,
    betas: (f64, f64),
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

    pub fn new(parameters: Vec<Parameter>, lr: f64, betas: (f64, f64)) -> Self {
        let m = build_momentum(&parameters);
        Self {
            parameters,
            m,
            lr,
            betas,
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
        let (beta_1, beta_2) = self.betas;
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };

            // the step's direction uses β1 and the *old* momentum
            let c = beta_1 * self.m[i].clone() + (1. - beta_1) * grad.clone();
            let new_parameters = self.parameters[i].detach() + d * self.lr * c.sign();
            // then the momentum is updated, with β2
            self.m[i] = beta_2 * self.m[i].clone() + (1. - beta_2) * grad;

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
