use pyo3::prelude::*;

use delta::optim::RMSProp;

use super::rust_parameters;
use crate::nn::parameter::PyParameter;

// Python name `RMSprop` and `alpha` for β, with defaults, as in PyTorch
py_optimizer!(PyRMSprop, "RMSprop", RMSProp, {
    #[new]
    #[pyo3(signature = (parameters, lr=1e-2, alpha=0.99))]
    fn new(parameters: Vec<PyRef<'_, PyParameter>>, lr: f64, alpha: f64) -> Self {
        Self {
            inner: RMSProp::new(rust_parameters(parameters), lr, alpha),
        }
    }
});
