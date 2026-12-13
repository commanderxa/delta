use delta_tensor::{Tensor, normalize_dim, op::Op, tensor::impl_::TensorImpl};

pub fn relu(x: Tensor) -> Tensor {
    let mut data = x.to_vec();
    for item in data.iter_mut() {
        *item = if *item > 0.0 { *item } else { 0.0 }
    }
    let shape = x.shape();
    let inner = TensorImpl::from_op(data, &shape, vec![x], Op::ReLU);
    Tensor::new(inner)
}

pub fn sigmoid(x: Tensor) -> Tensor {
    let data = ((-x.clone()).exp() + 1.0 as f64).pow(-1);
    let inner = TensorImpl::from_op(data.to_vec(), &x.shape(), vec![x.clone()], Op::Sigmoid);
    Tensor::new(inner)
}

pub fn softmax(x: Tensor, dim: isize) -> Tensor {
    let shape = x.shape();
    // a negative `dim` counts from the end: -1 is the last dimension
    let dim = normalize_dim(dim, shape.len());

    let mut shape2 = shape.clone();
    assert_eq!(
        dim,
        shape.len() - 1,
        "Softmax for dimensions other than the last one is not supported."
    );
    let mut result = vec![0.0; x.numel()];
    let data = x.to_vec();
    // get batch dimensions if they exist
    let mut batches: Vec<usize> = vec![];
    for i in 2..shape.len() {
        batches.push(shape[i - 2]);
    }
    // remove batch dimensions from the A tensor shape
    shape2.drain(0..batches.len());
    let batch_prod = batches.iter().product::<usize>();
    let m = shape2[0];
    let n = shape2[1];
    // iterate over the batch dimensions
    // `k` is a batch dimension
    for k in 0..batch_prod {
        for i in 0..m {
            let _x = &data[(k * m + i * n)..(k * m + i * n + n)];
            // do operations
            let max_x = _x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exp_x: Vec<f64> = _x.iter().map(|&xi| (xi - max_x).exp()).collect();
            let sum_exp_x: f64 = exp_x.iter().sum();
            result[(k * m + i * n)..(k * m + i * n + n)]
                .copy_from_slice(&exp_x.iter().map(|&ei| ei / sum_exp_x).collect::<Vec<f64>>());
        }
    }
    // create new tensor
    let inner = TensorImpl::from_op(result, &shape, vec![x.clone()], Op::Softmax(x, dim));
    Tensor::new(inner)
}

/// One-hot encoding of class indices, like PyTorch's `F.one_hot`.
///
/// Every value of `tensor` is a class index stored as `f64` (`2.0` is class 2).
/// The result has the shape of `tensor` plus a last dimension of size
/// `num_classes`, with `1.0` at each index and `0.0` elsewhere: `[2., 0.]`
/// with 3 classes gives `[[0., 0., 1.], [1., 0., 0.]]`.
///
/// `num_classes = -1` uses the size of the input's last dimension.
///
/// Indices are cast with `as usize`: a fractional index is truncated and a
/// negative one becomes 0. Panics if an index is `>= num_classes`.
pub fn one_hot(tensor: &Tensor, num_classes: isize) -> Tensor {
    let shape = tensor.shape();
    
    let mut n_cls = num_classes as usize;
    if num_classes == -1 {
        n_cls = shape.clone().into_iter().rev().collect::<Vec<usize>>()[0];
    }

    let data = tensor.to_vec();
    
    let mut out_shape = shape;
    out_shape.extend_from_slice(&[n_cls]);
    let mut result = vec![];
    for d in data {
        let mut row = vec![0.0; n_cls];
        row[d as usize] = 1.0;
        result.extend_from_slice(&row);
    }

    let inner = TensorImpl::new(result, &out_shape);
    Tensor::new(inner)
}
