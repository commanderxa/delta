use crate::{Tensor, tensor::impl_::TensorImpl};

pub fn sum(tensor: &Tensor, dim: Option<usize>, keepdim: bool) -> Tensor {
    let (data, shape) = sum_values(tensor, dim, keepdim);
    reduced(data, &shape)
}

pub fn mean(tensor: &Tensor, dim: Option<usize>, keepdim: bool) -> Tensor {
    let count = match dim {
        None => tensor.numel(),
        Some(d) => tensor.shape()[d],
    };
    assert!(count > 0, "mean of empty tensor is undefined");
    let (mut data, shape) = sum_values(tensor, dim, keepdim);
    data.iter_mut().for_each(|v| *v /= count as f64);
    reduced(data, &shape)
}

pub fn min(tensor: &Tensor, dim: Option<usize>, keepdim: bool) -> Tensor {
    extremum(tensor, dim, keepdim, f64::INFINITY, |a, b| {
        if a.is_nan() {
            a
        } else if b.is_nan() || b < a {
            b
        } else {
            a
        }
    })
}

pub fn max(tensor: &Tensor, dim: Option<usize>, keepdim: bool) -> Tensor {
    extremum(tensor, dim, keepdim, f64::NEG_INFINITY, |a, b| {
        if a.is_nan() {
            a
        } else if b.is_nan() || b > a {
            b
        } else {
            a
        }
    })
}

/// Shared body of `min` and `max`: `pick` keeps the smaller or larger
/// of two values, starting from `init`.
fn extremum(
    tensor: &Tensor,
    dim: Option<usize>,
    keepdim: bool,
    init: f64,
    pick: fn(f64, f64) -> f64,
) -> Tensor {
    assert!(
        tensor.numel() > 0,
        "max/min of an empty tensor is undefined"
    );
    let (data, shape) = match dim {
        None => {
            let shape = if keepdim {
                vec![1; tensor.shape().len()]
            } else {
                vec![]
            };
            (vec![tensor.to_vec().into_iter().fold(init, pick)], shape)
        }
        Some(d) => reduce_dim(tensor, d, keepdim, init, pick),
    };
    reduced(data, &shape)
}

pub fn cat(tensors: &[Tensor], dim: usize) -> Tensor {
    // Compute output shape
    let mut out_shape = tensors[0].shape();
    out_shape[dim] = tensors.iter().map(|t| t.shape()[dim]).sum();

    // Collect contiguous data from each tensor
    let mut data = Vec::with_capacity(out_shape.iter().product());

    // Iterate over all positions except `dim`, then gather slices
    let outer: usize = out_shape[..dim].iter().product();
    let inner: usize = out_shape[dim + 1..].iter().product();

    let mut items = vec![];
    for t in tensors {
        items.push(t.to_vec());
    }
    for o in 0..outer {
        for (t, item) in tensors.iter().zip(&items) {
            let slice_len = t.shape()[dim] * inner;
            let offset = o * slice_len;
            data.extend_from_slice(&item[offset..offset + slice_len]);
        }
    }

    let inner_data = TensorImpl::new(data, &out_shape);
    Tensor::new(inner_data)
}

// ── reduction helpers ────────────────────────────────────────────────

/// Values and shape of `sum`, shared with `mean`.
fn sum_values(tensor: &Tensor, dim: Option<usize>, keepdim: bool) -> (Vec<f64>, Vec<usize>) {
    match dim {
        None => (
            vec![tensor.to_vec().iter().sum()],
            all_reduced_shape(tensor, keepdim),
        ),
        Some(d) => reduce_dim(tensor, d, keepdim, 0.0, |a, b| a + b),
    }
}

/// Reduces along `dim` with `f`, starting from `init` in every slice.
/// Returns the values (row-major) and the output shape.
fn reduce_dim(
    tensor: &Tensor,
    dim: usize,
    keepdim: bool,
    init: f64,
    f: impl Fn(f64, f64) -> f64,
) -> (Vec<f64>, Vec<usize>) {
    let shape = tensor.shape();
    let input = tensor.to_vec();
    // view the input as [outer, reduce, inner] and reduce the middle axis
    let outer: usize = shape[..dim].iter().product();
    let reduce = shape[dim];
    let inner: usize = shape[dim + 1..].iter().product();

    let mut out = vec![init; outer * inner];
    for o in 0..outer {
        for r in 0..reduce {
            for i in 0..inner {
                let acc = &mut out[o * inner + i];
                *acc = f(*acc, input[(o * reduce + r) * inner + i]);
            }
        }
    }
    (out, dim_reduced_shape(tensor, dim, keepdim))
}

/// Shape of `sum`/`mean` over all elements: all ones with `keepdim`,
/// otherwise `[1]`.
fn all_reduced_shape(tensor: &Tensor, keepdim: bool) -> Vec<usize> {
    if keepdim {
        vec![1; tensor.shape().len().max(1)]
    } else {
        vec![1]
    }
}

/// Shape after reducing `dim`: kept as 1, or removed (a 1-D input then
/// gives a 0-D result).
fn dim_reduced_shape(tensor: &Tensor, dim: usize, keepdim: bool) -> Vec<usize> {
    let mut shape = tensor.shape();
    if keepdim {
        shape[dim] = 1;
    } else {
        shape.remove(dim);
    }
    shape
}

/// Wraps a reduction result into a tensor that records `op` on `self`.
fn reduced(data: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::new(TensorImpl::new(data, shape))
}
