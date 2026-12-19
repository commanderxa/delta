// modules
// pub use delta_data as data;
pub use delta_nn as nn;
pub use delta_optim as optim;

// structs
pub use delta_tensor::Tensor;

// enums
pub use delta_tensor::dtype::{DType, PromoteError, default_dtype, promote};
// pub use delta_tensor::Device;
// pub use delta_tensor::device::{cpu, cuda};
// pub use delta_tensor::tensor::dtype::{
//     DType, bfloat16, bool, float8, float16, float32, float64, int8, int16, int32, int64,
// };

// functions
// pub use delta_tensor::tensor::dtype::{get_default_dtype, set_default_dtype};
pub use delta_tensor::tensor::init::*;

// macros: `delta::tensor!` / `delta::randn!`. A `use` brings every item of
// that name, so this also (re-)exports the functions `tensor` / `randn` and
// the module `delta::tensor`.
pub use delta_tensor::tensor::operations::*;
pub use delta_tensor::{randn, tensor};

// autograd
pub use delta_tensor::{GradFn, is_grad_enabled, no_grad};

// dataset
pub use delta_data as data;
