// first, so the macros can be used by the modules declared below
#[macro_use]
mod macros;

pub mod functions;
// #[cfg(feature = "cuda")]
// pub mod cuda;
// #[macro_use]
// pub mod device;
pub mod dtype;
pub mod element;
pub(crate) mod kernels;
pub mod tensor;

// use std::sync::RwLock;

// define short paths
// pub use device::*;
pub use dtype::*;
pub use tensor::Tensor;
pub use tensor::init::*;
pub use tensor::operations::*;
// pub use delta_macros::tensor;

// autograd
pub use functions::{GradFn, is_grad_enabled, no_grad};
// pub use tensor::impl_::TensorImpl;
// pub use tensor::repr::{FloatTensorRepr, NumTensorRepr, TensorRepr};
// pub use tensor::storage::Storage;
// pub use tensor::storage_impl::StorageRepr;

// static DEFAULT_DTYPE: RwLock<DType> = RwLock::new(crate::float32);

// TODO: TO REMOVE
pub mod data;
