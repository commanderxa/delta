use crate::Tensor;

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

pub fn sum(input: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    input.sum(dim, keepdim)
}

pub fn mean(input: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    input.mean(dim, keepdim)
}

pub fn cat(tensors: &[Tensor], dim: isize) -> Tensor {
    Tensor::cat(tensors, dim)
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

/// `x^n` for every element, with an integer exponent `n`. Same as
/// `tensor.clone().pow(n)` (that method takes the tensor by value).
pub fn pow(tensor: &Tensor, n: i32) -> Tensor {
    tensor.clone().pow(n)
}
