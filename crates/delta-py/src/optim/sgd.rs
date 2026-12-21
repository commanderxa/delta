use pyo3::prelude::*;

use delta::optim::SGD;

use super::rust_parameters;
use crate::nn::parameter::PyParameter;

py_optimizer!(PySGD, "SGD", SGD, {
    #[new]
    #[pyo3(signature = (parameters, lr))]
    fn new(parameters: Vec<PyRef<'_, PyParameter>>, lr: f64) -> Self {
        Self {
            inner: SGD::new(rust_parameters(parameters), lr),
        }
    }
});
