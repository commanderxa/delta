use pyo3::prelude::*;

use delta::optim::Adam;

use super::rust_parameters;
use crate::nn::parameter::PyParameter;

// defaults as in PyTorch
py_optimizer!(PyAdam, "Adam", Adam, {
    #[new]
    #[pyo3(signature = (parameters, lr=1e-3, betas=(0.9, 0.999)))]
    fn new(parameters: Vec<PyRef<'_, PyParameter>>, lr: f64, betas: (f64, f64)) -> Self {
        Self {
            inner: Adam::new(rust_parameters(parameters), lr, betas),
        }
    }
});
