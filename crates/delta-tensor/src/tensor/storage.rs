use std::{cell::RefCell, rc::Rc};

use float8::F8E4M3;
use num_traits::AsPrimitive;

use crate::{DType, element::Element};

#[derive(Debug, Clone)]
pub struct Storage(Rc<RefCell<StorageData>>);

#[derive(Debug, Clone)]
pub enum StorageData {
    Bool(Vec<bool>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F8E4M3(Vec<F8E4M3>),
    F16(Vec<half::f16>),
    BF16(Vec<half::bf16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl StorageData {
    pub fn dtype(&self) -> DType {
        match self {
            StorageData::Bool(_) => DType::Bool,
            StorageData::I8(_) => DType::I8,
            StorageData::I16(_) => DType::I16,
            StorageData::I32(_) => DType::I32,
            StorageData::I64(_) => DType::I64,
            StorageData::F8E4M3(_) => DType::F8E4M3,
            StorageData::F16(_) => DType::F16,
            StorageData::BF16(_) => DType::BF16,
            StorageData::F32(_) => DType::F32,
            StorageData::F64(_) => DType::F64,
        }
    }
}

/// Conversion between a storage element and f64, the type of the current
/// f64 API (`get`, `set`, `to_vec`, ...).
///
/// Numbers convert like Rust's `as` (via `AsPrimitive`): float -> int
/// truncates and saturates, NaN -> 0, wide -> narrow float rounds. `bool` has
/// no `as` conversion to or from f64, so it is written out: `true` is 1.0, and
/// any non-zero value (NaN included) is `true`, as in PyTorch.
///
/// Call it as `F64Cast::to_f64(x)`: half/float8 types have inherent
/// `to_f64`/`from_f64` methods that would otherwise be picked first.
pub(crate) trait F64Cast: Copy {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

macro_rules! impl_f64_cast {
    ($($t:ty),+) => {$(
        impl F64Cast for $t {
            fn to_f64(self) -> f64 {
                self.as_()
            }
            fn from_f64(v: f64) -> Self {
                v.as_()
            }
        }
    )+};
}

impl_f64_cast!(i8, i16, i32, i64, F8E4M3, half::f16, half::bf16, f32, f64);

/// Converts every value; the element type comes from the call site.
fn from_f64_all<T: F64Cast>(data: &[f64]) -> Vec<T> {
    data.iter().map(|&x| T::from_f64(x)).collect()
}

impl F64Cast for bool {
    fn to_f64(self) -> f64 {
        if self { 1.0 } else { 0.0 }
    }
    fn from_f64(v: f64) -> Self {
        v != 0.0
    }
}

macro_rules! with_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            StorageData::Bool($v) => $body,
            StorageData::I8($v) => $body,
            StorageData::I16($v) => $body,
            StorageData::I32($v) => $body,
            StorageData::I64($v) => $body,
            StorageData::F8E4M3($v) => $body,
            StorageData::F16($v) => $body,
            StorageData::BF16($v) => $body,
            StorageData::F32($v) => $body,
            StorageData::F64($v) => $body,
        }
    };
}

impl Storage {
    pub fn new(data: Vec<f64>) -> Self {
        Self(Rc::new(RefCell::new(StorageData::F64(data))))
    }

    pub fn get(&self, i: usize) -> f64 {
        with_data!(&*self.0.borrow(), v => F64Cast::to_f64(v[i]))
    }

    pub fn set(&self, i: usize, value: f64) {
        with_data!(&mut *self.0.borrow_mut(), v => v[i] = F64Cast::from_f64(value));
    }

    pub fn len(&self) -> usize {
        with_data!(&*self.0.borrow(), v => v.len())
    }

    pub fn to_vec(&self) -> Vec<f64> {
        with_data!(&*self.0.borrow(), v => v.iter().map(|&a| F64Cast::to_f64(a)).collect())
    }

    pub fn fill_with(&self, mut f: impl FnMut() -> f64) {
        with_data!(&mut *self.0.borrow_mut(), v => v.fill_with(|| F64Cast::from_f64(f())));
    }

    /// Replaces the whole buffer. Panics if the length changes, since views
    /// sharing this storage index into it.
    pub fn replace(&self, data: Vec<f64>) {
        assert_eq!(data.len(), self.len(), "Storage::replace: length mismatch");
        // keeps the storage's dtype: the f64 values are cast into it
        with_data!(&mut *self.0.borrow_mut(), v => *v = data.iter().map(|&x| F64Cast::from_f64(x)).collect());
    }

    /// Wraps a typed buffer; the dtype comes from `T`.
    pub fn new_typed<T: Element>(v: Vec<T>) -> Self {
        Self(Rc::new(RefCell::new(T::wrap(v))))
    }

    /// Builds storage of `dtype` from f64 values (exact for every float dtype,
    /// rounding when `dtype` is narrower).
    pub fn from_f64(data: Vec<f64>, dtype: DType) -> Self {
        let d = match dtype {
            DType::Bool => StorageData::Bool(from_f64_all(&data)),
            DType::I8 => StorageData::I8(from_f64_all(&data)),
            DType::I16 => StorageData::I16(from_f64_all(&data)),
            DType::I32 => StorageData::I32(from_f64_all(&data)),
            DType::I64 => StorageData::I64(from_f64_all(&data)),
            DType::F8E4M3 => StorageData::F8E4M3(from_f64_all(&data)),
            DType::F16 => StorageData::F16(from_f64_all(&data)),
            DType::BF16 => StorageData::BF16(from_f64_all(&data)),
            DType::F32 => StorageData::F32(from_f64_all(&data)),
            DType::F64 => StorageData::F64(data),
        };
        Self(Rc::new(RefCell::new(d)))
    }

    pub fn dtype(&self) -> DType {
        self.0.borrow().dtype()
    }

    /// Copies the whole buffer into new storage of `dtype`. Copies the raw
    /// buffer, not a view's logical elements: use `Tensor::to` for tensors.
    pub fn to_dtype(&self, dtype: DType) -> Storage {
        Self::from_f64(self.to_vec(), dtype)
    }
}
