use std::{cell::RefCell, rc::Rc};

use float8::F8E4M3;
use num_traits::AsPrimitive;

use crate::{DType, element::Element};

#[derive(Debug, Clone)]
pub struct Storage(Rc<RefCell<StorageData>>);

#[derive(Debug, Clone)]
pub enum StorageData {
    F8E4M3(Vec<F8E4M3>),
    F16(Vec<half::f16>),
    BF16(Vec<half::bf16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl StorageData {
    pub fn dtype(&self) -> DType {
        match self {
            StorageData::F8E4M3(_) => DType::F8E4M3,
            StorageData::F16(_) => DType::F16,
            StorageData::BF16(_) => DType::BF16,
            StorageData::F32(_) => DType::F32,
            StorageData::F64(_) => DType::F64,
        }
    }
}

/// Converts any element to f64. Goes through `AsPrimitive` because half/float8
/// types have an inherent `to_f64()` that would shadow `ToPrimitive::to_f64`.
fn as_f64<T: AsPrimitive<f64>>(x: T) -> f64 {
    x.as_()
}

macro_rules! with_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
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
        with_data!(&*self.0.borrow(), v => as_f64(v[i]))
    }

    pub fn set(&self, i: usize, value: f64) {
        with_data!(&mut *self.0.borrow_mut(), v => v[i] = value.as_());
    }

    pub fn len(&self) -> usize {
        with_data!(&*self.0.borrow(), v => v.len())
    }

    pub fn to_vec(&self) -> Vec<f64> {
        with_data!(&*self.0.borrow(), v => v.iter().map(|&a| as_f64(a)).collect())
    }

    pub fn fill_with(&self, mut f: impl FnMut() -> f64) {
        with_data!(&mut *self.0.borrow_mut(), v => v.fill_with(|| f().as_()));
    }

    /// Replaces the whole buffer. Panics if the length changes, since views
    /// sharing this storage index into it.
    pub fn replace(&self, data: Vec<f64>) {
        assert_eq!(data.len(), self.len(), "Storage::replace: length mismatch");
        // keeps the storage's dtype: the f64 values are cast into it
        with_data!(&mut *self.0.borrow_mut(), v => *v = data.iter().map(|x| x.as_()).collect());
    }

    /// Wraps a typed buffer; the dtype comes from `T`.
    pub fn new_typed<T: Element>(v: Vec<T>) -> Self {
        Self(Rc::new(RefCell::new(T::wrap(v))))
    }

    /// Builds storage of `dtype` from f64 values (exact for every float dtype,
    /// rounding when `dtype` is narrower).
    pub fn from_f64(data: Vec<f64>, dtype: DType) -> Self {
        let d = match dtype {
            DType::F8E4M3 => StorageData::F8E4M3(data.iter().map(|x| x.as_()).collect()),
            DType::F16 => StorageData::F16(data.iter().map(|x| x.as_()).collect()),
            DType::BF16 => StorageData::BF16(data.iter().map(|x| x.as_()).collect()),
            DType::F32 => StorageData::F32(data.iter().map(|x| x.as_()).collect()),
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
