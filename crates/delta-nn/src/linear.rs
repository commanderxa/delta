use std::collections::HashMap;

use delta_tensor::{Tensor, ivalue::IValue, linalg};

use crate::{Module, Parameter};

/// # `Linear` Layer
///
/// Contains of:
/// - weight
/// - bias
///
/// Linear layer performs: `x @ W + b`,
/// where:
/// - `x` is input
/// - `W` is weight
/// - `b` is bias
// #[derive(Module, Clone)]
pub struct Linear {
    // #[param]
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, bias: bool) -> Self {
        let k = 1.0 / (in_features as f64).sqrt();
        let _weight = Parameter(delta_tensor::uniform(&[in_features, out_features], -k, k));
        let _bias = if bias {
            Some(Parameter(delta_tensor::uniform(&[out_features], -k, k)))
        } else {
            None
        };
        Self {
            weight: _weight,
            bias: _bias,
        }
    }

    /// Applies the layer to `x`: `x @ W`, plus `b` if the layer has a bias.
    pub fn call(&self, x: Tensor) -> Tensor {
        let y = linalg::matmul(x, self.weight.0.clone());
        match &self.bias {
            Some(bias) => y + bias.0.clone(),
            None => y,
        }
    }
}

impl Module for Linear {
    fn module_name(&self) -> String {
        "Linear".to_owned()
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut parameters = vec![self.weight.clone()];
        if let Some(bias) = &self.bias {
            parameters.push(bias.clone());
        }
        parameters
    }

    fn forward(&self, args: Vec<IValue>, _kwargs: HashMap<String, IValue>) -> IValue {
        let x = match &args[0] {
            IValue::Tensor(t) => t.clone(),
            _ => panic!("Linear expects a Tensor as first argument"),
        };
        IValue::Tensor(self.call(x))
    }
}
