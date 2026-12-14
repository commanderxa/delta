use pyo3::prelude::*;

use crate::{nn::parameter::PyParameter, tensor::PyTensor};
use delta::nn::{Forward, Linear};

/// Rust-backed linear layer. Exposed as `delta.nn._Linear` and wrapped by the
/// Python `delta.nn.Linear` module, which registers its parameters.
#[pyclass(name = "_Linear", module = "delta.nn", unsendable)]
pub struct PyLinear {
    inner: Linear,
}

#[pymethods]
impl PyLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, bias = true))]
    fn new(in_features: usize, out_features: usize, bias: bool) -> Self {
        Self {
            inner: Linear::new(in_features, out_features, bias),
        }
    }

    /// The weight, shape `[in_features, out_features]`. Shares storage with the
    /// layer, so optimizer updates are visible to it.
    #[getter]
    fn weight(&self) -> PyParameter {
        PyParameter {
            inner: self.inner.weight.clone(),
        }
    }

    /// The bias, shape `[out_features]`, or `None` if the layer has none.
    #[getter]
    fn bias(&self) -> Option<PyParameter> {
        self.inner
            .bias
            .as_ref()
            .map(|b| PyParameter { inner: b.clone() })
    }

    /// Computes `x @ weight + bias`.
    fn forward(&self, x: PyRef<'_, PyTensor>) -> PyTensor {
        PyTensor {
            inner: self.inner.forward(&x.inner),
        }
    }
}
