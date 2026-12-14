use pyo3::prelude::*;

use delta::DType;

pub fn register_submodule(_: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    parent.add_class::<PyDType>()?;
    // module-level constants, as in PyTorch: `delta.float32`, ...
    for d in ALL {
        parent.add(d.name(), PyDType(d))?;
    }
    // PyTorch's aliases
    for (alias, d) in [
        ("short", DType::I16),
        ("int", DType::I32),
        ("long", DType::I64),
        ("half", DType::F16),
        ("float", DType::F32),
        ("double", DType::F64),
    ] {
        parent.add(alias, PyDType(d))?;
    }
    parent.add(
        "get_default_dtype",
        wrap_pyfunction!(get_default_dtype, parent)?,
    )?;
    Ok(())
}

/// Every dtype, in the order of `DType`.
const ALL: [DType; 10] = [
    DType::Bool,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F8E4M3,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
];

/// A tensor's element type: `delta.float32`, `delta.bfloat16`, ...
///
/// Immutable and hashable, so dtypes can be compared with `==` and used as
/// dict keys.
#[pyclass(name = "dtype", module = "delta", frozen, eq, hash, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDType(pub(crate) DType);

#[pymethods]
impl PyDType {
    /// Size of one element in bytes.
    #[getter]
    fn itemsize(&self) -> usize {
        self.0.size()
    }

    #[getter]
    fn is_floating_point(&self) -> bool {
        self.0.is_float()
    }

    fn __repr__(&self) -> String {
        format!("delta.{}", self.0.name())
    }
}

/// The dtype tensors get when none is given.
#[pyfunction]
fn get_default_dtype() -> PyDType {
    PyDType(delta::default_dtype())
}

/// Resolves a `dtype=` argument: `None` means `default`.
pub(crate) fn or_default(dtype: Option<PyDType>, default: DType) -> DType {
    dtype.map_or(default, |d| d.0)
}
