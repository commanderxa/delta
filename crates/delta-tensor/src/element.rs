use std::fmt::Debug;

use float8::F8E4M3;
use half::{bf16, f16};

use crate::{DType, tensor::storage::StorageData};

// Three levels, from what every dtype can do to what only floats can:
//
//   Element       every storable type, `bool` included (store, copy, compare)
//   NumElement    integers and floats: arithmetic (add, mul, sum, ...)
//   FloatElement  floats only: exp, log, softmax, gradients
//
// Kernels ask for the weakest level they need, so `bool` tensors get the
// ops that make sense for them and a compile error for the rest.

/// A Rust type that can live in a `Storage`: ties the type to its `DType`
/// and to its `StorageData` variant.
pub trait Element: Copy + PartialOrd + Debug + 'static {
    const DTYPE: DType;
    fn wrap(v: Vec<Self>) -> StorageData; // Vec<f32> -> StorageData::F32
    fn slice(d: &StorageData) -> Option<&[Self]>; // Some only if the variant matches
}

/// Element types with arithmetic: integers and floats, not `bool`.
pub trait NumElement: Element + num_traits::Num + num_traits::NumCast {}

/// Element types that support float math (exp, log, ...).
pub trait FloatElement: NumElement + num_traits::Float {}

/// `impl_element!(f32, F32)`: `F32` names both the `DType` and the
/// `StorageData` variant, so it must be an `ident`, not an `expr`.
macro_rules! impl_element {
    ($t:ty, $variant:ident) => {
        impl Element for $t {
            const DTYPE: DType = DType::$variant;

            fn wrap(v: Vec<Self>) -> StorageData {
                StorageData::$variant(v)
            }

            fn slice(d: &StorageData) -> Option<&[Self]> {
                match d {
                    StorageData::$variant(v) => Some(v),
                    _ => None,
                }
            }
        }
    };
}

macro_rules! impl_num_element {
    ($($t:ty),+) => {
        $(impl NumElement for $t {})+
    };
}

macro_rules! impl_float_element {
    ($($t:ty),+) => {
        $(impl FloatElement for $t {})+
    };
}

impl_element!(bool, Bool);
impl_element!(i8, I8);
impl_element!(i16, I16);
impl_element!(i32, I32);
impl_element!(i64, I64);
impl_element!(F8E4M3, F8E4M3);
impl_element!(f16, F16);
impl_element!(bf16, BF16);
impl_element!(f32, F32);
impl_element!(f64, F64);

impl_num_element!(i8, i16, i32, i64, F8E4M3, f16, bf16, f32, f64);
impl_float_element!(F8E4M3, f16, bf16, f32, f64);
