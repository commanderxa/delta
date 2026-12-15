use crate::{
    Tensor,
    functions::{GradFn, unreduce},
    kernels, normalize_dim, normalize_opt_dim,
};

//    ---    //
//    SUM    //
//    ---    //

/// Each input element adds 1x to its slice's sum: the gradient is the
/// output gradient repeated over the reduced dimension.
struct SumBackward {
    input_shape: Vec<usize>,
    dim: Option<usize>,
}
impl GradFn for SumBackward {
    fn name(&self) -> &'static str {
        "Sum"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(unreduce(g, &self.input_shape, self.dim))]
    }
}

pub fn sum(a: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    let dim = normalize_opt_dim(a, dim);
    let out = kernels::aggregation::sum(a, dim, keepdim);
    out.with_grad_fn(vec![a.clone()], || SumBackward {
        input_shape: a.shape(),
        dim,
    })
}

//    ----    //
//    MEAN    //
//    ----    //

/// Like `Sum`, scaled by `1 / count`.
struct MeanBackward {
    input_shape: Vec<usize>,
    dim: Option<usize>,
    count: usize,
}
impl GradFn for MeanBackward {
    fn name(&self) -> &'static str {
        "Mean"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let scale = 1.0 / self.count as f64;
        vec![Some(unreduce(g, &self.input_shape, self.dim) * scale)]
    }
}

pub fn mean(a: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    let dim = normalize_opt_dim(a, dim);
    let out = kernels::aggregation::mean(a, dim, keepdim);
    out.with_grad_fn(vec![a.clone()], || MeanBackward {
        input_shape: a.shape(),
        dim,
        count: match dim {
            None => a.numel(),
            Some(d) => a.shape()[d],
        },
    })
}

//    -------    //
//    MIN/MAX    //
//    -------    //

/// The gradient goes to the element(s) that were picked; ties share it
/// equally. The extremum is recomputed from the saved input rather than
/// saved (saving the output would be an `Rc` cycle).
struct ExtremumBackward {
    input: Tensor,
    dim: Option<usize>,
    is_max: bool,
}
impl GradFn for ExtremumBackward {
    fn name(&self) -> &'static str {
        if self.is_max { "Max" } else { "Min" }
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let x = self.input.to_vec();
        let pick = if self.is_max {
            kernels::aggregation::max
        } else {
            kernels::aggregation::min
        };
        let out = pick(&self.input, self.dim, true).to_vec(); // one value per slice
        let grad = g.to_vec(); // one gradient per slice
        let in_shape = self.input.shape();
        // view the input as [outer, reduce, inner]; dim = None: one slice
        let (outer, reduce, inner) = match self.dim {
            None => (1, x.len(), 1),
            Some(d) => (
                in_shape[..d].iter().product(),
                in_shape[d],
                in_shape[d + 1..].iter().product(),
            ),
        };
        let mut dx = vec![0.0; x.len()];
        for o in 0..outer {
            for i in 0..inner {
                let (m, gv) = (out[o * inner + i], grad[o * inner + i]);
                let idx = |r: usize| (o * reduce + r) * inner + i;
                let ties = (0..reduce).filter(|&r| x[idx(r)] == m).count() as f64;
                for r in (0..reduce).filter(|&r| x[idx(r)] == m) {
                    dx[idx(r)] = gv / ties;
                }
            }
        }
        vec![Some(Tensor::from_vec(dx, &in_shape))]
    }
}

pub fn min(a: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    let dim = normalize_opt_dim(a, dim);
    let out = kernels::aggregation::min(a, dim, keepdim);
    out.with_grad_fn(vec![a.clone()], || ExtremumBackward {
        input: a.clone(),
        dim,
        is_max: false,
    })
}

pub fn max(a: &Tensor, dim: Option<isize>, keepdim: bool) -> Tensor {
    let dim = normalize_opt_dim(a, dim);
    let out = kernels::aggregation::max(a, dim, keepdim);
    out.with_grad_fn(vec![a.clone()], || ExtremumBackward {
        input: a.clone(),
        dim,
        is_max: true,
    })
}

//    ---    //
//    CAT    //
//    ---    //

/// Cuts the output gradient back into one piece per input, along `dim`.
struct CatBackward {
    dim: usize,
    input_shapes: Vec<Vec<usize>>,
}
impl GradFn for CatBackward {
    fn name(&self) -> &'static str {
        "Cat"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let grad = g.to_vec();
        let shape = &self.input_shapes[0];
        let outer: usize = shape[..self.dim].iter().product();
        let inner: usize = shape[self.dim + 1..].iter().product();

        // one gradient buffer per input, in the same order as `prev`
        let mut pieces: Vec<Vec<f64>> = vec![Vec::new(); self.input_shapes.len()];
        let mut cursor = 0;
        for _ in 0..outer {
            for (piece, s) in pieces.iter_mut().zip(&self.input_shapes) {
                let len = s[self.dim] * inner;
                piece.extend_from_slice(&grad[cursor..cursor + len]);
                cursor += len;
            }
        }
        debug_assert_eq!(cursor, grad.len());

        pieces
            .into_iter()
            .zip(&self.input_shapes)
            .map(|(p, s)| Some(Tensor::from_vec(p, s)))
            .collect()
    }
}

/// Concatenates `tensors` along `dim`. All tensors must have the same shape
/// except in `dim`; a negative `dim` counts from the end.
pub fn cat(tensors: &[Tensor], dim: isize) -> Tensor {
    assert!(!tensors.is_empty(), "cat: need at least one tensor");
    let ndim = tensors[0].shape().len();
    let dim = normalize_dim(dim, ndim);
    for t in tensors.iter().skip(1) {
        assert_eq!(
            t.shape().len(),
            ndim,
            "cat: all tensors must have same number of dims"
        );
        for d in (0..ndim).filter(|&d| d != dim) {
            assert_eq!(
                t.shape()[d],
                tensors[0].shape()[d],
                "cat: shape mismatch on dim {d}"
            );
        }
    }
    let out = kernels::aggregation::cat(tensors, dim);
    out.with_grad_fn(tensors.to_vec(), || CatBackward {
        dim,
        input_shapes: tensors.iter().map(Tensor::shape).collect(),
    })
}
