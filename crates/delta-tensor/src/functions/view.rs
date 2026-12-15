//! Ops that change how elements are read, not their values: views,
//! reshapes, expansion and dtype casts.

use crate::{
    DType, Tensor,
    functions::{GradFn, sum_to_shape},
    kernels,
};

//    ---------    //
//    TRANSPOSE    //
//    ---------    //

/// Swapping the same two dims again puts the gradient back in place.
struct TransposeBackward {
    dim0: usize,
    dim1: usize,
}
impl GradFn for TransposeBackward {
    fn name(&self) -> &'static str {
        "Transpose"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.transpose(self.dim0, self.dim1))]
    }
}

pub fn transpose(a: &Tensor, dim0: usize, dim1: usize) -> Tensor {
    let out = kernels::view::transpose(a, dim0, dim1);
    out.with_grad_fn(vec![a.clone()], || TransposeBackward { dim0, dim1 })
}

//    ----    //
//    CAST    //
//    ----    //

/// A cast does not change values, so its derivative is 1; the gradient is
/// cast back so that it has the input's dtype.
struct CastBackward {
    from: DType,
}
impl GradFn for CastBackward {
    fn name(&self) -> &'static str {
        "Cast"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.to(self.from))]
    }
}

pub fn to(a: &Tensor, dtype: DType) -> Tensor {
    let from = a.dtype();
    if from == dtype {
        return a.clone(); // same node, no copy; PyTorch does this too
    }
    let out = kernels::view::cast(a, dtype);
    out.with_grad_fn(vec![a.clone()], || CastBackward { from })
}

//    ----------------------    //
//    VIEW / RESHAPE / SQUEEZE  //
//    ----------------------    //

/// Same elements in the same logical order, new shape: the gradient only
/// needs the input's shape back. Shared by `view`, `reshape`, `squeeze`
/// and `unsqueeze`.
struct ViewBackward {
    input_shape: Vec<usize>,
}
impl GradFn for ViewBackward {
    fn name(&self) -> &'static str {
        "View"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.reshape(&self.input_shape))]
    }
}

fn view_backward(a: &Tensor) -> ViewBackward {
    ViewBackward {
        input_shape: a.shape(),
    }
}

pub fn view(a: &Tensor, shape: &[usize]) -> Tensor {
    let old_len = a.numel();
    let new_len = shape.iter().product();
    assert_eq!(
        old_len, new_len,
        "Length of the new shape: {new_len} does not match the length of the old one: {old_len}"
    );
    // a view only reinterprets the shape, so the elements must already
    // lie in storage in row-major order (not transposed or expanded)
    assert!(
        a.inner.borrow().is_contiguous(),
        "view size is not compatible with size and stride of input tensor. Use .reshape(...) instead"
    );
    let out = kernels::view::view(a, shape);
    out.with_grad_fn(vec![a.clone()], || view_backward(a))
}

pub fn reshape(a: &Tensor, shape: &[usize]) -> Tensor {
    let old_len = a.numel();
    let new_len = shape.iter().product();
    assert_eq!(
        old_len, new_len,
        "Length of the new shape: {new_len} does not match the length of the old one: {old_len}"
    );
    // contiguous: share the storage
    if a.inner.borrow().is_contiguous() {
        return view(a, shape);
    }
    // otherwise copy the elements, in logical order, into new storage;
    // the logical order is unchanged, so backward is the same as `view`
    let out = kernels::view::reshape(a, shape);
    out.with_grad_fn(vec![a.clone()], || view_backward(a))
}

pub fn unsqueeze(a: &Tensor, dim: usize) -> Tensor {
    let ndim = a.shape().len();
    assert!(
        dim <= ndim,
        "Dimension out of range (expected range of [0, {ndim}])"
    );
    let out = kernels::view::unsqueeze(a, dim);
    out.with_grad_fn(vec![a.clone()], || view_backward(a))
}

pub fn squeeze(a: &Tensor, dim: &[usize]) -> Tensor {
    let out = kernels::view::squeeze(a, dim);
    out.with_grad_fn(vec![a.clone()], || view_backward(a))
}

//    ------    //
//    EXPAND    //
//    ------    //

/// Each input element is read by several output positions: sum them.
struct ExpandBackward {
    input_shape: Vec<usize>,
}
impl GradFn for ExpandBackward {
    fn name(&self) -> &'static str {
        "Expand"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(sum_to_shape(g.clone(), &self.input_shape))]
    }
}

pub fn expand(a: &Tensor, new_shape: &[usize]) -> Tensor {
    assert!(
        a.shape().len() <= new_shape.len(),
        "The number of sizes provided ({}) must be equal or greater than the number of sizes in the tensor ({})",
        new_shape.len(),
        a.shape().len(),
    );
    let out = kernels::view::expand(a, new_shape);
    out.with_grad_fn(vec![a.clone()], || ExpandBackward {
        input_shape: a.shape(),
    })
}
