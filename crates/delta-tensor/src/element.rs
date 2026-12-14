use std::fmt::Debug;

use float8::F8E4M3;
use half::{bf16, f16};

use crate::{DType, tensor::storage::StorageData};

/// A Rust type that can live in a `Storage`: ties the type to its `DType`
/// and to its `StorageData` variant.
pub trait Element:
    Copy + PartialOrd + Debug + num_traits::Num + num_traits::NumCast + 'static
{
    const DTYPE: DType;
    fn wrap(v: Vec<Self>) -> StorageData; // Vec<f32> -> StorageData::F32
    fn slice(d: &StorageData) -> Option<&[Self]>; // Some only if the variant matches
}
/// Element types that support float math (exp, log, ...).
pub trait FloatElement: Element + num_traits::Float {}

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

        impl FloatElement for $t {}
    };
}

impl_element!(F8E4M3, F8E4M3);
impl_element!(f16, F16);
impl_element!(bf16, BF16);
impl_element!(f32, F32);
impl_element!(f64, F64);
