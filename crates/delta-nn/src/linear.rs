use delta_tensor::{Tensor, linalg};

use crate::{Forward, Module, Parameter};

/// # `Linear` Layer
///
/// Computes `x @ W + b`, where:
/// - `x` is the input, shape `[.., in_features]`
/// - `W` is the weight, shape `[in_features, out_features]`
/// - `b` is the optional bias, shape `[out_features]`
///
/// Both are initialized from `U(-k, k)` with `k = 1 / sqrt(in_features)`,
/// as in PyTorch.
#[derive(Module, Clone)]
pub struct Linear {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, bias: bool) -> Self {
        let k = 1.0 / (in_features as f64).sqrt();
        let weight = Parameter(delta_tensor::uniform(&[in_features, out_features], -k, k));
        let bias = bias.then(|| Parameter(delta_tensor::uniform(&[out_features], -k, k)));
        Self { weight, bias }
    }
}

impl Forward for Linear {
    /// `x @ W`, plus `b` if the layer has a bias.
    fn forward(&self, x: &Tensor) -> Tensor {
        let y = linalg::matmul(x.clone(), self.weight.0.clone());
        match &self.bias {
            Some(bias) => y + bias.0.clone(),
            None => y,
        }
    }
}
