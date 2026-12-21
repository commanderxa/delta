use crate::{Tensor, functions};

/// Turns a dimension that may count from the end into an index:
/// for a tensor with `ndim` dimensions, `-1` is the last one and
/// `-ndim` the first, so the valid range is `-ndim..ndim`.
///
/// Panics if `dim` is outside that range.
pub fn normalize_dim(dim: isize, ndim: usize) -> usize {
    let n = ndim as isize;
    assert!(
        (-n..n).contains(&dim),
        "dim {dim} out of range for a {ndim}-D tensor (expected {}..={})",
        -n,
        n - 1
    );
    if dim < 0 {
        (dim + n) as usize
    } else {
        dim as usize
    }
}

/// `dim` with negative values counted from the end (see `normalize_dim`).
pub fn normalize_opt_dim(tensor: &Tensor, dim: Option<isize>) -> Option<usize> {
    dim.map(|d| normalize_dim(d, tensor.shape().len()))
}

pub fn sum(input: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    input.sum(dim, keepdim)
}

pub fn mean(input: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    input.mean(dim, keepdim)
}

/// Concatenates a slice of tensors along the given dimension.
/// All tensors must have the same shape except in the `dim` axis.
pub fn cat(tensors: &[Tensor], dim: isize) -> Tensor {
    functions::aggregation::cat(tensors, dim)
}

pub fn log(tensor: &Tensor) -> Tensor {
    tensor.log()
}

pub fn log2(tensor: &Tensor) -> Tensor {
    tensor.log2()
}

pub fn log10(tensor: &Tensor) -> Tensor {
    tensor.log10()
}

pub fn min(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    tensor.min(dim, keepdim)
}

pub fn max(tensor: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    tensor.max(dim, keepdim)
}

/// `e^x` for every element. Same as `tensor.exp()`.
pub fn exp(tensor: &Tensor) -> Tensor {
    tensor.exp()
}

/// `x^n` for every element (`n` may be fractional). Same as
/// `tensor.clone().pow(n)` (that method takes the tensor by value).
pub fn pow(tensor: &Tensor, n: f64) -> Tensor {
    tensor.clone().pow(n)
}

/// Square root of every element. Same as `tensor.clone().sqrt()`.
pub fn sqrt(tensor: &Tensor) -> Tensor {
    tensor.clone().sqrt()
}

/// Degrees to radians: `x * pi / 180`.
pub fn deg2rad(deg: &Tensor) -> Tensor {
    functions::trig::deg2rad(deg)
}

/// Radians to degrees: `x * 180 / pi`.
pub fn rad2deg(rad: &Tensor) -> Tensor {
    functions::trig::rad2deg(rad)
}

// Free-function forms of the methods. They must call `functions`, not
// `kernels`: a kernel only computes values and records no graph.

/// Same as `tensor.sin()`.
pub fn sin(tensor: &Tensor) -> Tensor {
    tensor.sin()
}

/// Same as `tensor.cos()`.
pub fn cos(tensor: &Tensor) -> Tensor {
    tensor.cos()
}

/// Same as `tensor.tan()`.
pub fn tan(tensor: &Tensor) -> Tensor {
    tensor.tan()
}

/// Same as `tensor.sign()`.
pub fn sign(tensor: &Tensor) -> Tensor {
    tensor.sign()
}

/// Matrix product `a @ b`; `a` may have leading batch dimensions.
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    functions::product::matmul(a, b)
}

/// Cross product of 3-element vectors along the last dimension.
pub fn cross(a: &Tensor, b: &Tensor) -> Tensor {
    functions::product::cross(a, b)
}
