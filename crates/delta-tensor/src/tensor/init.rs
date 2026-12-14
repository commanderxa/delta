use crate::{DType, Tensor, default_dtype, tensor::impl_::TensorImpl};

// Each constructor has two forms, since Rust has no default arguments:
// `f(..)` uses `default_dtype()` (the `_like` ones use the input's dtype),
// `f_with(.., dtype)` takes the dtype explicitly.

/// Create a new tensor from the given data and the shape.
pub fn tensor(data: &[f64], shape: &[usize]) -> Tensor {
    tensor_with(data, shape, default_dtype())
}

/// Like `tensor`, stored as `dtype`.
pub fn tensor_with(data: &[f64], shape: &[usize], dtype: DType) -> Tensor {
    assert_eq!(
        data.len(),
        shape.iter().product(),
        "The length of the tensor does not match the shape"
    );
    let inner = TensorImpl::from_vec_dtype(data.to_vec(), shape, dtype);
    Tensor::new(inner)
}

/// Creates a new tensor with the random values between 0 and 1
pub fn randn(shape: &[usize]) -> Tensor {
    randn_with(shape, default_dtype())
}

/// Like `randn`, stored as `dtype`.
pub fn randn_with(shape: &[usize], dtype: DType) -> Tensor {
    let mut inner = TensorImpl::from_vec_dtype(vec![0.0; shape.iter().product()], shape, dtype);
    Tensor::fill_tensor(&mut inner, 0.0..1.0);
    Tensor::new(inner)
}

/// Tensor with values drawn uniformly from [low, high).
pub fn uniform(shape: &[usize], low: f64, high: f64) -> Tensor {
    uniform_with(shape, low, high, default_dtype())
}

/// Like `uniform`, stored as `dtype`. Values are drawn in f64 and then
/// rounded to `dtype`, so a narrow dtype can round up to `high`.
pub fn uniform_with(shape: &[usize], low: f64, high: f64, dtype: DType) -> Tensor {
    let mut inner = TensorImpl::from_vec_dtype(vec![0.0; shape.iter().product()], shape, dtype);
    Tensor::fill_tensor(&mut inner, low..high);
    Tensor::new(inner)
}

/// Creates a new tensor, where all the values are 0.
pub fn zeros(shape: &[usize]) -> Tensor {
    zeros_with(shape, default_dtype())
}

/// Like `zeros`, stored as `dtype`.
pub fn zeros_with(shape: &[usize], dtype: DType) -> Tensor {
    let inner = TensorImpl::from_vec_dtype(vec![0.; shape.iter().product()], shape, dtype);
    Tensor::new(inner)
}

/// Creates a new tensor like the inputted one, where all the values are 0.
/// It takes the input's shape and dtype, like PyTorch's `zeros_like`.
pub fn zeros_like(tensor: &Tensor) -> Tensor {
    zeros_like_with(tensor, tensor.dtype())
}

/// Like `zeros_like`, stored as `dtype` instead of the input's dtype.
pub fn zeros_like_with(tensor: &Tensor, dtype: DType) -> Tensor {
    let shape = tensor.shape();
    let inner = TensorImpl::from_vec_dtype(vec![0.; shape.iter().product()], &shape, dtype);
    Tensor::new(inner)
}

/// Creates a new tensor, where all the values are 1.
pub fn ones(shape: &[usize]) -> Tensor {
    ones_with(shape, default_dtype())
}

/// Like `ones`, stored as `dtype`.
pub fn ones_with(shape: &[usize], dtype: DType) -> Tensor {
    let inner = TensorImpl::from_vec_dtype(vec![1.; shape.iter().product()], shape, dtype);
    Tensor::new(inner)
}

/// Creates a new tensor like the inputted one, where all the values are 1.
/// It takes the input's shape and dtype, like PyTorch's `ones_like`.
pub fn ones_like(tensor: &Tensor) -> Tensor {
    ones_like_with(tensor, tensor.dtype())
}

/// Like `ones_like`, stored as `dtype` instead of the input's dtype.
pub fn ones_like_with(tensor: &Tensor, dtype: DType) -> Tensor {
    let shape = tensor.shape();
    let inner = TensorImpl::from_vec_dtype(vec![1.; shape.iter().product()], &shape, dtype);
    Tensor::new(inner)
}

/// Creates a new tensor, where the values on the main diagonal are ones
/// and the rest values are zeros.
pub fn eye(n: usize) -> Tensor {
    eye_with(n, default_dtype())
}

/// Like `eye`, stored as `dtype`.
pub fn eye_with(n: usize, dtype: DType) -> Tensor {
    assert!(n > 0, "`n` cannot be less than 1.");
    let shape = &[n, n];
    let mut array: Vec<f64> = vec![0.; n * n];
    for i in 0..n {
        array[i * n + i] = 1.;
    }
    let inner = TensorImpl::from_vec_dtype(array, shape, dtype);
    Tensor::new(inner)
}

/// Generates a tesnor within a given range with a step.
///
/// The `start` is inclusive and the `end` is exclusive.
///
/// Note:
/// * (`end` - `start`) / `step` has to be an integer
/// * if `end` - `start` is negative, then `step` has to be negative
/// * if `end` - `start` is positive, then `step` has to be positive
pub fn arange(start: f64, end: f64, step: f64) -> Tensor {
    arange_with(start, end, step, default_dtype())
}

/// Like `arange`, stored as `dtype`.
pub fn arange_with(start: f64, end: f64, step: f64, dtype: DType) -> Tensor {
    let len = (end - start) / step;
    // necessary cheks
    assert_eq!(
        len.fract(),
        0.,
        "Cannot generate a range, since the length of the tensor is not an integer, try to use other parameters"
    );
    if end - start < 1.0 && step > 0.0 {
        panic!("Cannot generate a range, since the step is wrong, try to make it negative");
    } else if end - start > 1.0 && step < 0.0 {
        panic!("Cannot generate a range, since the step is wrong, try to make it positive");
    }
    // new tensor
    let mut data = Vec::with_capacity(len as usize);
    for i in 0..len as usize {
        data.push(start + (step * i as f64));
    }
    let shape = &[len as usize];
    let inner = TensorImpl::from_vec_dtype(data, shape, dtype);
    Tensor::new(inner)
}
