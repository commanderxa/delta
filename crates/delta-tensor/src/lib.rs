// first, so the macros can be used by the modules declared below
#[macro_use]
mod macros;

pub mod backward;
// #[cfg(feature = "cuda")]
// pub mod cuda;
// #[macro_use]
// pub mod device;
pub mod ivalue;
pub mod linalg;
pub mod op;
pub mod tensor;
pub mod dtype;
pub mod element;

// use std::sync::RwLock;

// define short paths
// pub use device::*;
pub use tensor::Tensor;
pub use tensor::init::*;
pub use tensor::operations::*;
pub use dtype::*;
// pub use delta_macros::tensor;

// short paths for crate-wide used
pub use op::Op;
// pub use tensor::impl_::TensorImpl;
// pub use tensor::repr::{FloatTensorRepr, NumTensorRepr, TensorRepr};
// pub use tensor::storage::Storage;
// pub use tensor::storage_impl::StorageRepr;

// static DEFAULT_DTYPE: RwLock<DType> = RwLock::new(crate::float32);


// TODO: TO REMOVE
pub mod data;