use pyo3::prelude::*;

use delta::optim::Adagrad;

use super::rust_parameters;
use crate::nn::parameter::PyParameter;

// default `lr` as in PyTorch
py_optimizer!(PyAdagrad, "Adagrad", Adagrad, {
    #[new]
    #[pyo3(signature = (parameters, lr=1e-2))]
    fn new(parameters: Vec<PyRef<'_, PyParameter>>, lr: f64) -> Self {
        Self {
            inner: Adagrad::new(rust_parameters(parameters), lr),
        }
    }
});
