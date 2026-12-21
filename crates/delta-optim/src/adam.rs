use delta_tensor::Tensor;

use crate::{build_momentum, nn::Parameter};

use super::Optim;

/// # Adam algorithm
///
/// Momentum plus a per-element step size (Kingma & Ba, 2014). For step
/// `t = 1, 2, ...`:
///
/// ```text
/// m = β1·m + (1-β1)·g          // running mean of the gradient
/// v = β2·v + (1-β2)·g²         // running mean of its square (≥ 0)
/// m̂ = m / (1-β1^t)             // bias correction: m and v start at 0,
/// v̂ = v / (1-β2^t)             // so early averages are too small
/// p = p - lr · m̂ / (√v̂ + ε)
/// ```
///
/// Same as PyTorch's `Adam` without weight decay or amsgrad. Its default
/// `betas` are `(0.9, 0.999)`.
#[derive(Clone)]
pub struct Adam {
    parameters: Vec<Parameter>,
    /// First moment: running mean of the gradients.
    m: Vec<Tensor>,
    /// Second moment: running mean of the squared gradients.
    v: Vec<Tensor>,
    lr: f64,
    betas: (f64, f64),
    /// Steps taken per parameter, for the bias correction. Per parameter
    /// (as in PyTorch): one that only starts getting gradients later starts
    /// its own count at 1.
    t: Vec<usize>,
    maximize: bool,
    epsilon: f64,
}

impl Adam {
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
        let v = build_momentum(&parameters);
        let t = vec![0; parameters.len()];
        Self {
            parameters,
            m,
            v,
            lr,
            betas,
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

impl Optim for Adam {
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
            // g², not g: with g the average can go negative, and its sqrt
            // below is NaN (that turned every parameter into NaN)
            self.v[i] = beta_2 * self.v[i].clone() + (1. - beta_2) * (grad.clone() * grad);

            let m_hat = self.m[i].clone() / bc_1;
            let v_hat = self.v[i].clone() / bc_2;

            // p = p ∓ lr · m̂ / (√v̂ + ε)
            let new_parameters =
                self.parameters[i].detach() + d * self.lr * m_hat / (v_hat.sqrt() + self.epsilon);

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
