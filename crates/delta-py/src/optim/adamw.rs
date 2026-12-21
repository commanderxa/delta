use pyo3::prelude::*;

use delta::optim::AdamW;

use super::rust_parameters;
use crate::nn::parameter::PyParameter;

// defaults as in PyTorch
py_optimizer!(PyAdamW, "AdamW", AdamW, {
    #[new]
    #[pyo3(signature = (parameters, lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-2))]
    fn new(
        parameters: Vec<PyRef<'_, PyParameter>>,
        lr: f64,
        betas: (f64, f64),
        weight_decay: f64,
    ) -> Self {
        Self {
            inner: AdamW::new(rust_parameters(parameters), lr, betas, weight_decay),
        }
    }
});
