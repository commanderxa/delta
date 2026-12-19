use delta_tensor::{GradFn, Tensor, no_grad, normalize_dim, tensor::impl_::TensorImpl};

//    ----    //
//    RELU    //
//    ----    //

/// d(relu)/dx = 1 where x > 0, else 0.
struct ReluBackward {
    x: Tensor,
}
impl GradFn for ReluBackward {
    fn name(&self) -> &'static str {
        "Relu"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let mask = self
            .x
            .to_vec()
            .iter()
            .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
            .collect();
        vec![Some(g.clone() * Tensor::from_vec(mask, &self.x.shape()))]
    }
}

/// `max(x, 0)` for every element.
pub fn relu(x: Tensor) -> Tensor {
    let data = x.to_vec().iter().map(|&v| v.max(0.0)).collect();
    let out = Tensor::from_vec(data, &x.shape());
    out.with_grad_fn(vec![x.clone()], || ReluBackward { x })
}

//    -------    //
//    SIGMOID    //
//    -------    //

fn sigmoid_values(x: &Tensor) -> Vec<f64> {
    x.to_vec()
        .iter()
        .map(|&v| 1.0 / (1.0 + (-v).exp()))
        .collect()
}

/// d(sigmoid)/dx = s * (1 - s), where `s` is the output. It is saved
/// detached: `out.clone()` would be the output node itself, which owns this
/// `GradFn`, so the graph would be an `Rc` cycle and never freed.
struct SigmoidBackward {
    out: Tensor,
}
impl GradFn for SigmoidBackward {
    fn name(&self) -> &'static str {
        "Sigmoid"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(
            g.clone() * self.out.clone() * (1.0 - self.out.clone()),
        )]
    }
}

/// `1 / (1 + e^-x)` for every element.
pub fn sigmoid(x: Tensor) -> Tensor {
    let out = Tensor::from_vec(sigmoid_values(&x), &x.shape());
    let saved = out.detach(); // shares the storage, no graph
    out.with_grad_fn(vec![x.clone()], || SigmoidBackward { out: saved })
}

//    -------    //
//    SOFTMAX    //
//    -------    //

/// `e^(x - max) / sum(e^(x - max))` along `dim`, without a graph.
/// Subtracting the maximum keeps `exp` from overflowing.
fn softmax_values(x: &Tensor, dim: isize) -> Tensor {
    no_grad(|| {
        let e = (x.clone() - x.max(Some(dim), true)).exp();
        e.clone() / e.sum(Some(dim), true)
    })
}

/// For `s = softmax(x)`: `dx = s * (g - sum(g * s, dim))`, with `s`
/// recomputed from the input.
struct SoftmaxBackward {
    x: Tensor,
    dim: isize,
}
impl GradFn for SoftmaxBackward {
    fn name(&self) -> &'static str {
        "Softmax"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let s = softmax_values(&self.x, self.dim);
        let dot = (g.clone() * s.clone()).sum(Some(self.dim), true);
        vec![Some(s * (g.clone() - dot))]
    }
}

/// Softmax along `dim`; a negative `dim` counts from the end.
pub fn softmax(x: Tensor, dim: isize) -> Tensor {
    let dim = normalize_dim(dim, x.shape().len()) as isize;
    let out = softmax_values(&x, dim);
    out.with_grad_fn(vec![x.clone()], || SoftmaxBackward { x, dim })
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

/// `log(softmax(x))` along `dim` (all elements for `None`), computed as
/// `(x - m) - log(sum(e^(x - m)))` with `m` the maximum. That is stable:
/// no `exp` overflows, and no `log` of a tiny softmax value underflows to
/// `-inf`, which `softmax(x).log()` would give for very negative logits.
///
/// `m` only shifts the values and the result does not depend on it, so it
/// is detached: no gradient is computed through the `max`.
pub fn log_softmax(a: &Tensor, dim: Option<isize>) -> Tensor {
    let shifted = a.clone() - a.max(dim, true).detach();
    let lse = shifted.exp().sum(dim, true).log();
    shifted - lse
}
