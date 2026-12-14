// lets `#[derive(Module)]` refer to this crate as `::delta_nn` from inside it
extern crate self as delta_nn;

pub mod criterions;
pub mod functional;
pub mod linear;
pub mod module;
pub mod parameter;

// define short paths
// layers
pub use linear::Linear;
// criterions
pub use criterions::MSELoss;
// module: the traits, and the derive (same name, macro namespace)
pub use delta_macros::Module;
pub use module::{Forward, Module};
// parameter
pub use parameter::Parameter;
