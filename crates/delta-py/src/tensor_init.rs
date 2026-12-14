use pyo3::prelude::*;

use delta::default_dtype;

use crate::dtype::{PyDType, or_default};
use crate::tensor::PyTensor;

// Every constructor takes `dtype=None`, which means `delta.get_default_dtype()`
// (the `_like` ones: the input's dtype), as in PyTorch.

pub fn register_submodule(_: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    parent.add_function(wrap_pyfunction!(tensor, parent)?)?;
    parent.add_function(wrap_pyfunction!(randn, parent)?)?;
    parent.add_function(wrap_pyfunction!(uniform, parent)?)?;
    parent.add_function(wrap_pyfunction!(zeros, parent)?)?;
    parent.add_function(wrap_pyfunction!(zeros_like, parent)?)?;
    parent.add_function(wrap_pyfunction!(ones, parent)?)?;
    parent.add_function(wrap_pyfunction!(ones_like, parent)?)?;
    parent.add_function(wrap_pyfunction!(eye, parent)?)?;
    parent.add_function(wrap_pyfunction!(arange, parent)?)?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (obj, *, dtype=None))]
pub fn tensor(obj: &Bound<'_, PyAny>, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    let (data, shape) = crate::tensor::extract_nested(obj)?;
    Ok(PyTensor {
        inner: delta::tensor_with(&data, &shape, or_default(dtype, default_dtype())),
    })
}

#[pyfunction]
#[pyo3(signature = (shape, *, dtype=None))]
pub fn randn(shape: Vec<usize>, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: delta::randn_with(&shape, or_default(dtype, default_dtype())),
    })
}

#[pyfunction]
#[pyo3(signature = (shape, low=0.0, high=1.0, *, dtype=None))]
pub fn uniform(
    shape: Vec<usize>,
    low: f64,
    high: f64,
    dtype: Option<PyDType>,
) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: delta::uniform_with(&shape, low, high, or_default(dtype, default_dtype())),
    })
}

#[pyfunction]
#[pyo3(signature = (shape, *, dtype=None))]
pub fn zeros(shape: Vec<usize>, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: delta::zeros_with(&shape, or_default(dtype, default_dtype())),
    })
}

#[pyfunction]
#[pyo3(signature = (tensor, *, dtype=None))]
pub fn zeros_like(tensor: PyRef<'_, PyTensor>, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    let dtype = or_default(dtype, tensor.inner.dtype());
    Ok(PyTensor {
        inner: delta::zeros_like_with(&tensor.inner, dtype),
    })
}

#[pyfunction]
#[pyo3(signature = (shape, *, dtype=None))]
pub fn ones(shape: Vec<usize>, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: delta::ones_with(&shape, or_default(dtype, default_dtype())),
    })
}

#[pyfunction]
#[pyo3(signature = (tensor, *, dtype=None))]
pub fn ones_like(tensor: PyRef<'_, PyTensor>, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    let dtype = or_default(dtype, tensor.inner.dtype());
    Ok(PyTensor {
        inner: delta::ones_like_with(&tensor.inner, dtype),
    })
}

#[pyfunction]
#[pyo3(signature = (n, *, dtype=None))]
pub fn eye(n: usize, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: delta::eye_with(n, or_default(dtype, default_dtype())),
    })
}

#[pyfunction]
#[pyo3(signature = (start, end, step, *, dtype=None))]
pub fn arange(start: f64, end: f64, step: f64, dtype: Option<PyDType>) -> PyResult<PyTensor> {
    Ok(PyTensor {
        inner: delta::arange_with(start, end, step, or_default(dtype, default_dtype())),
    })
}
