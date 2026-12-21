//! `delta.optim`: Python classes for the Rust optimizers.

use pyo3::prelude::*;

/// Defines a Python optimizer class `$py` (named `$name` in Python) around
/// the Rust optimizer `$inner`. Every optimizer shares the same methods
/// (`step`, `zero_grad`, `lr`, ...); only the constructor differs, so it is
/// passed in as `$new`. (One `#[pymethods]` block per class: PyO3 allows
/// more only with its `multiple-pymethods` feature.)
macro_rules! py_optimizer {
    ($py:ident, $name:literal, $inner:ty, { $($new:tt)* }) => {
        #[pyclass(name = $name, module = "delta.optim", unsendable)]
        pub struct $py {
            pub(crate) inner: $inner,
        }

        #[pymethods]
        impl $py {
            $($new)*

            #[getter]
            fn lr(&self) -> f64 {
                self.inner.lr()
            }

            #[getter]
            fn is_maximize(&self) -> bool {
                self.inner.is_maximize()
            }

            /// Updates the parameters from their gradients.
            fn step(&mut self) {
                delta::optim::Optim::step(&mut self.inner);
            }

            /// Drops the gradients (`grad` becomes `None`).
            fn zero_grad(&self) {
                delta::optim::Optim::zero_grad(&self.inner);
            }

            /// Multiplies the learning rate by `gamma`.
            fn change_lr(&mut self, gamma: f64) {
                delta::optim::Optim::change_lr(&mut self.inner, gamma);
            }

            fn maximize(&mut self) {
                self.inner.maximize();
            }

            fn minimize(&mut self) {
                self.inner.minimize();
            }
        }
    };
}

/// The Rust parameters behind a list of Python `Parameter`s. They share
/// storage, so the optimizer's updates are seen from Python.
fn rust_parameters(
    parameters: Vec<PyRef<'_, crate::nn::parameter::PyParameter>>,
) -> Vec<delta::nn::Parameter> {
    parameters.into_iter().map(|p| p.inner.clone()).collect()
}

pub mod adagrad;
pub mod adam;
pub mod adamw;
pub mod lion;
pub mod rmsprop;
pub mod sgd;

pub fn register_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let optim = PyModule::new(py, "_delta.optim")?;
    optim.add_class::<sgd::PySGD>()?;
    optim.add_class::<adagrad::PyAdagrad>()?;
    optim.add_class::<rmsprop::PyRMSprop>()?;
    optim.add_class::<adam::PyAdam>()?;
    optim.add_class::<adamw::PyAdamW>()?;
    optim.add_class::<lion::PyLion>()?;
    parent.add_submodule(&optim)?;
    Ok(())
}
