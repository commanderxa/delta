use delta::nn::Parameter;
use pyo3::prelude::*;

use crate::tensor::PyTensor;

#[pyclass(
    name = "Parameter",
    module = "delta.nn",
    unsendable,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyParameter {
    pub(crate) inner: Parameter,
}

#[pymethods]
impl PyParameter {
    #[new]
    fn new(tensor: PyRef<'_, PyTensor>) -> Self {
        Self {
            inner: Parameter(tensor.inner.clone()),
        }
    }

    // Delegate tensor methods so it behaves like a Tensor in Python
    #[getter]
    fn grad(&self) -> Option<Vec<f64>> {
        self.inner.0.grad()
    }

    fn to_list(&self) -> Vec<f64> {
        self.inner.0.to_vec()
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.0.shape()
    }

    #[getter]
    fn data(&self) -> PyTensor {
        PyTensor {
            inner: self.inner.0.clone(),
        }
    }
}
