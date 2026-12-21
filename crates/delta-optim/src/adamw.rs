use delta_tensor::{Tensor, zeros_like};

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # AdamW algorithm
#[derive(Clone)]
pub struct AdamW {
    parameters: Vec<Parameter>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    lr: f64,
    betas: (f64, f64),
    weight_decay: f64,
    t: usize,
    maximize: bool,
    epsilon: f64,
}

impl AdamW {
    pub fn lr(&self) -> f64 {
        self.lr
    }

    pub fn is_maximize(&self) -> bool {
        self.maximize
    }

    pub fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    pub fn new(parameters: Vec<Parameter>, lr: f64, betas: (f64, f64), weight_decay: f64) -> Self {
        let m = build_momentum(parameters.clone());
        let v = build_momentum(parameters.clone());
        Self {
            parameters,
            m,
            v,
            lr,
            betas,
            weight_decay,
            t: 0,
            maximize: false,
            epsilon: 1e-8,
        }
    }

    fn build_momentum(parameters: Vec<Parameter>) -> Vec<Tensor> {
        let mut out = vec![];
        for p in parameters {
            out.push(zeros_like(&p.detach()).requires_grad(false))
        }
        out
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

impl Optim for AdamW {
    fn step(&mut self) {
        self.t += 1;
        let beta_1 = self.betas.0;
        let beta_2 = self.betas.1;
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };

            self.m[i] = beta_1 * self.m[i].clone() + (1. - beta_1) * grad.clone();
            self.v[i] = beta_2 * self.v[i].clone() + (1. - beta_2) * grad;

            let m_t = self.m[i].clone() / (1. - beta_1.powi(self.t as i32));
            let v_t = self.v[i].clone() / (1. - beta_2.powi(self.t as i32));

            let mut new_parameters: Tensor =
                self.parameters[i].detach() + d * self.lr * m_t / (v_t.sqrt() + self.epsilon);

            new_parameters =
                new_parameters + d * self.lr * self.weight_decay * self.parameters[i].detach();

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
