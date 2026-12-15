use crate::{
    DType, Tensor,
    tensor::{impl_::TensorImpl, storage::Storage},
};

pub fn transpose(tensor: &Tensor, dim0: usize, dim1: usize) -> Tensor {
    let (mut shape, mut stride, offset) = tensor.layout();
    // 0-D and 1-D tensors have nothing to transpose: a plain view. (Never
    // return `tensor` itself: the caller attaches a grad_fn to the result.)
    if shape.len() >= 2 {
        shape.swap(dim0, dim1);
        stride.swap(dim0, dim1);
    }
    Tensor::new(TensorImpl::view_of(tensor, shape, stride, offset))
}

pub fn cast(tensor: &Tensor, dtype: DType) -> Tensor {
    let t = tensor.inner.borrow();
    // values() reads a view in logical order, so transposed or expanded
    // tensors are cast as they appear, not as their storage is laid out.
    // Going through f64 is exact for every float dtype.
    let storage = Storage::from_f64(t.values(), dtype);
    let inner = TensorImpl::from_storage(storage, &tensor.shape());
    Tensor::new(inner)
}

pub fn view(tensor: &Tensor, shape: &[usize]) -> Tensor {
    let offset = tensor.inner.borrow().offset;
    Tensor::new(TensorImpl::view_of(
        tensor,
        shape.to_vec(),
        TensorImpl::contiguous_stride(shape),
        offset,
    ))
}

pub fn reshape(tensor: &Tensor, shape: &[usize]) -> Tensor {
    Tensor::new(TensorImpl::new(tensor.to_vec(), shape))
}

pub fn unsqueeze(tensor: &Tensor, dim: usize) -> Tensor {
    let (mut shape, mut stride, offset) = tensor.layout();
    let replica = if dim < shape.len() { stride[dim] } else { 1 };
    shape.insert(dim, 1);
    stride.insert(dim, replica);
    Tensor::new(TensorImpl::view_of(tensor, shape, stride, offset))
}

pub fn squeeze(tensor: &Tensor, dim: &[usize]) -> Tensor {
    let (mut shape, mut stride, offset) = tensor.layout();
    // dims to consider, removed from the back so earlier indices stay valid
    let mut dims: Vec<usize> = if dim.is_empty() {
        (0..shape.len()).collect()
    } else {
        dim.to_vec()
    };
    dims.sort_unstable();
    dims.dedup();
    for &d in dims.iter().rev() {
        if shape[d] == 1 {
            shape.remove(d);
            stride.remove(d);
        }
    }
    Tensor::new(TensorImpl::view_of(tensor, shape, stride, offset))
}

pub fn expand(tensor: &Tensor, new_shape: &[usize]) -> Tensor {
    let (mut _old_shape, mut stride, offset) = tensor.layout();
    // check if batch dims have to be added in th front
    let dims_to_add = new_shape.len() - _old_shape.len();
    let mut old_shape: Vec<usize> = vec![1; dims_to_add];
    // push neccessary front batch dims
    for _ in 0..dims_to_add {
        stride.insert(0, stride.first().copied().unwrap_or(1));
    }
    // append the rest of the shape
    old_shape.append(&mut _old_shape);
    // check if sizes are consistent
    for i in (0..new_shape.len()).rev() {
        assert!(
            old_shape[i] == new_shape[i] || (old_shape[i] == 1),
            "The expanded size of the tensor ({}) must match the existing size ({}) at dimension ({})",
            new_shape[i],
            old_shape[i],
            i,
        );
        // set expanded dim strides to 0
        if old_shape[i] == 1 && new_shape[i] > 1 {
            stride[i] = 0;
        }
    }

    Tensor::new(TensorImpl::view_of(
        tensor,
        new_shape.to_vec(),
        stride,
        offset,
    ))
}
