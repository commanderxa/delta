use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # AdamW algorithm
///
/// Adam with *decoupled* weight decay (Loshchilov & Hutter, 2017): the
/// parameter is shrunk directly, instead of adding `λ·p` to the gradient
/// (which Adam would then rescale per element):
///
/// ```text
/// p = p - lr·λ·p               // decay, from the old p
/// p = p - lr · m̂ / (√v̂ + ε)    // the Adam step (see `Adam`)
/// ```
///
/// Same as PyTorch's `AdamW` without amsgrad. Its defaults are
/// `betas = (0.9, 0.999)` and `weight_decay = 0.01`.
#[derive(Clone)]
pub struct AdamW {
    parameters: Vec<Parameter>,
    /// First moment: running mean of the gradients.
    m: Vec<Tensor>,
    /// Second moment: running mean of the squared gradients.
    v: Vec<Tensor>,
    lr: f64,
    betas: (f64, f64),
    /// `λ`: how much of the parameter is removed per step (times `lr`).
    weight_decay: f64,
    /// Steps taken per parameter, for the bias correction. Per parameter
    /// (as in PyTorch): one that only starts getting gradients later starts
    /// its own count at 1.
    t: Vec<usize>,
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
        let m = build_momentum(&parameters);
        let v = build_momentum(&parameters);
        let t = vec![0; parameters.len()];
        Self {
            parameters,
            m,
            v,
            lr,
            betas,
            weight_decay,
            t,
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

impl Optim for AdamW {
    fn step(&mut self) {
        let (beta_1, beta_2) = self.betas;
        let d = self.direction();
        for i in 0..self.parameters.len() {
            // no gradient (unused or frozen parameter): leave it unchanged
            let Some(grad) = self.parameters[i].grad() else {
                continue;
            };
            self.t[i] += 1;
            // bias corrections: 1 - β^t
            let bc_1 = 1. - beta_1.powi(self.t[i] as i32);
            let bc_2 = 1. - beta_2.powi(self.t[i] as i32);

            self.m[i] = beta_1 * self.m[i].clone() + (1. - beta_1) * grad.clone();
            // g², not g (the sqrt of a negative average is NaN)
            self.v[i] = beta_2 * self.v[i].clone() + (1. - beta_2) * (grad.clone() * grad);

            let m_hat = self.m[i].clone() / bc_1;
            let v_hat = self.v[i].clone() / bc_2;

            // Decay always shrinks p toward 0, also when maximizing: it is
            // not part of the gradient, so `d` does not apply (as in PyTorch).
            let new_parameters = self.parameters[i].detach() * (1. - self.lr * self.weight_decay)
                + d * self.lr * m_hat / (v_hat.sqrt() + self.epsilon);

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
