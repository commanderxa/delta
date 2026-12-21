use pyo3::prelude::*;

use delta::optim::LION;

use super::rust_parameters;
use crate::nn::parameter::PyParameter;

// Python name `Lion` (as in lion-pytorch); defaults from the paper: its
// steps are ±lr, so lr is 3-10x smaller than Adam's
py_optimizer!(PyLion, "Lion", LION, {
    #[new]
    #[pyo3(signature = (parameters, lr=1e-4, betas=(0.9, 0.99)))]
    fn new(parameters: Vec<PyRef<'_, PyParameter>>, lr: f64, betas: (f64, f64)) -> Self {
        Self {
            inner: LION::new(rust_parameters(parameters), lr, betas),
        }
    }
});
