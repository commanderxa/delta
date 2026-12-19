use delta::Tensor;
use delta::nn::functional as F;
use pyo3::prelude::*;

use crate::tensor::PyTensor;

pub fn register_submodule(_: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    parent.add_function(wrap_pyfunction!(sum, parent)?)?;
    parent.add_function(wrap_pyfunction!(mean, parent)?)?;
    parent.add_function(wrap_pyfunction!(min, parent)?)?;
    parent.add_function(wrap_pyfunction!(max, parent)?)?;
    parent.add_function(wrap_pyfunction!(exp, parent)?)?;
    parent.add_function(wrap_pyfunction!(log, parent)?)?;
    parent.add_function(wrap_pyfunction!(pow, parent)?)?;
    parent.add_function(wrap_pyfunction!(cat, parent)?)?;
    parent.add_function(wrap_pyfunction!(log_softmax, parent)?)?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn sum(input: PyRef<'_, PyTensor>, dim: Option<isize>, keepdim: bool) -> PyTensor {
    PyTensor {
        inner: input.inner.sum(dim, keepdim),
    }
}

#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn mean(input: PyRef<'_, PyTensor>, dim: Option<isize>, keepdim: bool) -> PyTensor {
    PyTensor {
        inner: input.inner.mean(dim, keepdim),
    }
}

#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn min(input: PyRef<'_, PyTensor>, dim: Option<isize>, keepdim: bool) -> PyTensor {
    PyTensor {
        inner: input.inner.min(dim, keepdim),
    }
}

#[pyfunction]
#[pyo3(signature = (input, dim=None, keepdim=false))]
pub fn max(input: PyRef<'_, PyTensor>, dim: Option<isize>, keepdim: bool) -> PyTensor {
    PyTensor {
        inner: input.inner.max(dim, keepdim),
    }
}

#[pyfunction]
pub fn exp(input: PyRef<'_, PyTensor>) -> PyTensor {
    PyTensor {
        inner: input.inner.exp(),
    }
}

#[pyfunction]
pub fn pow(input: PyRef<'_, PyTensor>, exponent: i32) -> PyTensor {
    PyTensor {
        inner: input.inner.clone().pow(exponent),
    }
}

#[pyfunction]
pub fn log(input: PyRef<'_, PyTensor>) -> PyTensor {
    PyTensor {
        inner: input.inner.log(),
    }
}

#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
pub fn cat(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyTensor {
    let rust_tensors: Vec<Tensor> = tensors.iter().map(|t| t.inner.clone()).collect();
    PyTensor {
        inner: Tensor::cat(&rust_tensors, dim),
    }
}

#[pyfunction]
#[pyo3(signature = (input, dim=-1))]
pub fn log_softmax(input: PyRef<'_, PyTensor>, dim: Option<isize>) -> PyTensor {
    PyTensor {
        inner: F::log_softmax(&input.inner, dim),
    }
}
