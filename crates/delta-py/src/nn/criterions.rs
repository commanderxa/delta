use pyo3::prelude::*;

use crate::tensor::PyTensor;
use delta::nn::{
    MSELoss,
    criterions::{CrossEntropyLoss, Reduction},
};

pub fn register_submodule(_py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    parent.add_class::<PyMSELoss>()?;
    parent.add_class::<PyCrossEntropyLoss>()?;
    parent.add_class::<PyReduction>()?;
    Ok(())
}

#[pyclass(module = "delta.nn", name = "Reduction", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyReduction {
    SUM = 0,
    MEAN = 1,
}

impl From<PyReduction> for Reduction {
    fn from(value: PyReduction) -> Self {
        match value {
            PyReduction::SUM => Reduction::SUM,
            PyReduction::MEAN => Reduction::MEAN,
        }
    }
}

#[pyclass(name = "MSELoss", module = "delta.nn", unsendable)]
#[derive(Clone)]
pub struct PyMSELoss {
    pub(crate) inner: MSELoss,
}

#[pymethods]
impl PyMSELoss {
    #[new]
    #[pyo3(signature = (reduction=PyReduction::MEAN))]
    fn new(reduction: Option<PyReduction>) -> Self {
        Self {
            inner: MSELoss::new(reduction.map(Into::into)),
        }
    }

    fn measure(&self, input: PyRef<'_, PyTensor>, target: PyRef<'_, PyTensor>) -> PyTensor {
        PyTensor {
            inner: self
                .inner
                .measure(input.inner.clone(), target.inner.clone()),
        }
    }

    fn __call__(&self, input: PyRef<'_, PyTensor>, target: PyRef<'_, PyTensor>) -> PyTensor {
        self.measure(input, target)
    }

    fn __repr__(&self) -> String {
        "MSELoss()".to_string()
    }
}

/// `nn.CrossEntropyLoss(weight=None, reduction=Reduction.MEAN)`, called as
/// `loss(input, target)` with logits `[N, C]` and either class indices `[N]`
/// or class probabilities `[N, C]`.
#[pyclass(name = "CrossEntropyLoss", module = "delta.nn", unsendable)]
#[derive(Clone)]
pub struct PyCrossEntropyLoss {
    pub(crate) inner: CrossEntropyLoss,
}

#[pymethods]
impl PyCrossEntropyLoss {
    #[new]
    #[pyo3(signature = (weight=None, reduction=PyReduction::MEAN))]
    fn new(weight: Option<PyRef<'_, PyTensor>>, reduction: Option<PyReduction>) -> Self {
        Self {
            inner: CrossEntropyLoss::new(
                reduction.map(Into::into),
                weight.map(|w| w.inner.clone()),
            ),
        }
    }

    fn measure(&self, input: PyRef<'_, PyTensor>, target: PyRef<'_, PyTensor>) -> PyTensor {
        PyTensor {
            inner: self
                .inner
                .measure(input.inner.clone(), target.inner.clone()),
        }
    }

    fn __call__(&self, input: PyRef<'_, PyTensor>, target: PyRef<'_, PyTensor>) -> PyTensor {
        self.measure(input, target)
    }

    fn __repr__(&self) -> String {
        "CrossEntropyLoss()".to_string()
    }
}
