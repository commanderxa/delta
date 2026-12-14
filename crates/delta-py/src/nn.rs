pub mod criterions;
pub mod functional;
pub mod linear;
pub mod parameter;

use pyo3::prelude::*;

use crate::nn::{linear::PyLinear, parameter::PyParameter};

pub fn register_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let nn = PyModule::new(py, "_delta.nn")?;
    nn.add_class::<PyParameter>()?;
    nn.add_class::<PyLinear>()?;
    functional::register_submodule(py, &nn)?;
    criterions::register_submodule(py, &nn)?;
    parent.add_submodule(&nn)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    // delta-py depends only on the `delta` facade, so the derive must
    // expand to `::delta::nn::...` here, not `::delta_nn::...`.
    use delta::nn::{Linear, Module};

    #[derive(Module)]
    struct Net {
        #[module]
        layer: Linear,
    }

    #[test]
    fn derive_through_the_delta_facade() {
        let net = Net {
            layer: Linear::new(2, 3, true),
        };
        assert_eq!(net.module_name(), "Net");
        assert_eq!(net.parameters().len(), 2);
    }
}
