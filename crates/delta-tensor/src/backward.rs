use crate::{Tensor, linalg, op::Op, tensor::impl_::TensorImpl};

/// Backward trait for backpropagation operation.
pub trait Backward {
    fn backward(&self, tensor: &Tensor);
}

/// `Backward` trait implemeted for `Op` where each operation has it's own
/// backpropagation operation.
impl Backward for Op {
    fn backward(&self, tensor: &Tensor) {
        let shape = tensor.shape();

        match self {
            // Addition backward
            // 1.0 * grad for both previous tensors
            // d(a ± b)/da = 1, d(a ± b)/db = ±1, each reduced to that input's shape
            Op::Add | Op::Sub => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                let (a, b) = (&t.prev[0], &t.prev[1]);
                let sign = if matches!(self, Op::Sub) { -1.0 } else { 1.0 };
                let gb = grad.iter().map(|g| sign * g).collect();
                a.add_to_grad(sum_to_shape(grad, &shape, &a.shape()));
                b.add_to_grad(sum_to_shape(gb, &shape, &b.shape()));
            }

            // d(a * b)/da = b, d(a * b)/db = a, each taken at the output shape, then reduced
            Op::Mul => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                let (a, b) = (&t.prev[0], &t.prev[1]);
                let a_vals = a.expand(&shape).to_vec();
                let b_vals = b.expand(&shape).to_vec();
                let ga = grad.iter().zip(&b_vals).map(|(g, bv)| g * bv).collect();
                let gb = grad.iter().zip(&a_vals).map(|(g, av)| g * av).collect();
                a.add_to_grad(sum_to_shape(ga, &shape, &a.shape()));
                b.add_to_grad(sum_to_shape(gb, &shape, &b.shape()));
            }

            // d(a / b)/da = 1 / b, d(a / b)/db = -a/b^2, each taken at the output shape, then reduced
            Op::Div => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                let (a, b) = (&t.prev[0], &t.prev[1]);
                let a_vals = a.expand(&shape).to_vec();
                let b_vals = b.expand(&shape).to_vec();
                let ga = grad
                    .iter()
                    .zip(&b_vals)
                    .map(|(g, bv)| g * 1. / bv)
                    .collect();
                let gb = grad
                    .iter()
                    .zip(&a_vals)
                    .zip(&b_vals)
                    .map(|((g, av), bv)| g * -av / bv.powi(2))
                    .collect();
                a.add_to_grad(sum_to_shape(ga, &shape, &a.shape()));
                b.add_to_grad(sum_to_shape(gb, &shape, &b.shape()));
            }

            Op::Sum { dim, keepdim } => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                let prev = &t.prev[0];
                let prev_shape = prev.shape();

                let back = match dim {
                    None => {
                        vec![grad[0]; prev.numel()]
                    }
                    Some(dim) => {
                        let mut grad_tensor =
                            crate::tensor(&grad, &tensor.shape()).requires_grad(false);

                        if !*keepdim {
                            let mut shape = prev_shape.clone();
                            shape[*dim] = 1;
                            grad_tensor = grad_tensor.reshape(&shape);
                        }

                        grad_tensor.expand(&prev_shape).to_vec()
                    }
                };

                prev.add_to_grad(back);
            }

            Op::Mean {
                dim,
                keepdim,
                count,
            } => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                let prev = &t.prev[0];
                let prev_shape = prev.shape();

                let mut back = match dim {
                    None => {
                        vec![grad[0]; prev.numel()]
                    }
                    Some(dim) => {
                        let mut grad_tensor =
                            crate::tensor(&grad, &tensor.shape()).requires_grad(false);

                        if !*keepdim {
                            let mut shape = prev_shape.clone();
                            shape[*dim] = 1;
                            grad_tensor = grad_tensor.reshape(&shape);
                        }

                        grad_tensor.expand(&prev_shape).to_vec()
                    }
                };

                let scale = 1.0 / *count as f64;
                for g in back.iter_mut() {
                    *g *= scale;
                }

                prev.add_to_grad(back);
            }

            Op::Min { dim, .. } | Op::Max { dim, .. } => {
                let t = tensor.inner.borrow();
                let x = t.prev[0].to_vec();
                let out = t.values(); // one extremum per slice
                let grad = grad_values(&t); // one gradient per slice
                let in_shape = t.prev[0].shape();
                // dim = None: the whole tensor is one slice
                let (outer, reduce, inner) = match dim {
                    None => (1, x.len(), 1),
                    Some(d) => (
                        in_shape[..*d].iter().product(),
                        in_shape[*d],
                        in_shape[d + 1..].iter().product(),
                    ),
                };
                let mut dx = vec![0.0; x.len()];
                for o in 0..outer {
                    for i in 0..inner {
                        let (m, g) = (out[o * inner + i], grad[o * inner + i]);
                        let idx = |r: usize| (o * reduce + r) * inner + i;
                        let ties = (0..reduce).filter(|&r| x[idx(r)] == m).count() as f64;
                        for r in (0..reduce).filter(|&r| x[idx(r)] == m) {
                            dx[idx(r)] = g / ties;
                        }
                    }
                }
                t.prev[0].add_to_grad(dx);
            }

            // Power backward
            // d(x^n)/dx * grad = n * x^(n-1) * grad
            Op::Pow(n) => {
                let t = tensor.inner.borrow();
                let n = *n;
                let data = t.prev[0].to_vec();
                let grad = grad_values(&t);
                t.prev[0].add_to_grad(
                    data.iter()
                        .zip(grad)
                        .map(|(x, g)| n as f64 * x.powi(n - 1) * g)
                        .collect(),
                );
            }

            // Exponent backward
            // d(e^x)/dx = e^x
            Op::Exp(_t) => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                t.prev[0].add_to_grad(
                    _t.exp()
                        .to_vec()
                        .iter()
                        .zip(grad)
                        .map(|(a, b)| a * b)
                        .collect(),
                );
            }

            // Logarithm backward
            // d(log_b(x)) / dx = 1 / (x * ln(b))
            Op::Log(base) => {
                let t = tensor.inner.borrow();
                let ln_b = base.ln();
                let dx = t.prev[0]
                    .to_vec()
                    .iter()
                    .zip(grad_values(&t))
                    .map(|(x, g)| g / (x * ln_b))
                    .collect();
                t.prev[0].add_to_grad(dx);
            }

            // Matrix Multiplication backward
            // da = dc @ b.T
            // db = a.T @ dc
            Op::MatMul => {
                let t = tensor.inner.borrow();
                let d_c = Tensor::new(TensorImpl::from_vec(grad_values(&t), &t.shape))
                    .requires_grad(false);
                let a = t.prev[0].t();
                let b = t.prev[1].t();
                t.prev[0].add_to_grad(linalg::matmul(d_c.clone(), b).to_vec());
                t.prev[1].add_to_grad(linalg::matmul(a, d_c).to_vec());
            }

            // Same elements in the same logical order: the gradient passes
            // through unchanged, only its shape is reinterpreted.
            Op::View => {
                let t = tensor.inner.borrow();
                t.prev[0].add_to_grad(grad_values(&t));
            }

            // out[.., i, .., j, ..] = in[.., j, .., i, ..]
            // so in_grad at an input index = grad at that index with dims swapped
            Op::Transpose { dim0, dim1 } => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);
                let in_shape = t.prev[0].shape();
                let out_stride = TensorImpl::contiguous_stride(&shape);
                let mut in_grad = vec![0.0; grad.len()];
                let mut idx = vec![0; in_shape.len()];
                for g in in_grad.iter_mut() {
                    let mut out_idx = idx.clone();
                    out_idx.swap(*dim0, *dim1);
                    let pos: usize = out_idx.iter().zip(&out_stride).map(|(i, s)| i * s).sum();
                    *g = grad[pos];
                    // next input index (odometer, row-major)
                    for d in (0..idx.len()).rev() {
                        idx[d] += 1;
                        if idx[d] < in_shape[d] {
                            break;
                        }
                        idx[d] = 0;
                    }
                }
                t.prev[0].add_to_grad(in_grad);
            }

            // each input element was read by several output positions: sum them
            Op::Expand => {
                let t = tensor.inner.borrow();
                let in_shape = t.prev[0].shape();
                t.prev[0].add_to_grad(sum_to_shape(grad_values(&t), &shape, &in_shape));
            }

            // Cross Section Multiplication backward
            Op::Cross => {
                todo!();
            }

            // ReLU backward
            // d(relu)/dx = { 1 if x > 0 else 0 }
            Op::ReLU => {
                let t = tensor.inner.borrow();
                let out = t.values();
                let dx = grad_values(&t)
                    .iter()
                    .zip(out)
                    .map(|(g, o)| if o > 0.0 { *g } else { 0.0 })
                    .collect();
                t.prev[0].add_to_grad(dx);
            }

            // Sigmoid backward
            // sigmoid function:        1 / (1 + exp(-x))
            // dx(sigmoid) function:    exp(-x) / (1 + exp(-x))^2
            Op::Sigmoid => {
                let t = tensor.inner.borrow();
                let sigmoid: Vec<f64> = t.values();
                let grad = grad_values(&t);
                let dx = grad
                    .iter()
                    .zip(sigmoid)
                    .map(|(a, b)| a * (b * (1. - b)))
                    .collect();
                t.prev[0].add_to_grad(dx);
            }

            Op::Softmax(x, _) => {
                let t = tensor.inner.borrow();
                let n = x.numel();
                let s = x.to_vec();
                let mut jacobian = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        if i == j {
                            jacobian[i * n + j] = s[i] * (1.0 - s[i]);
                        } else {
                            jacobian[i * n + j] = -s[i] * s[j];
                        }
                    }
                }
                let a = crate::tensor(&jacobian, &[n, n]).t();
                t.prev[0].add_to_grad(a.to_vec());
            }
            Op::Cat { dim } => {
                let t = tensor.inner.borrow();
                let grad = grad_values(&t);

                let outer = shape[..*dim].iter().product();
                let inner: usize = shape[*dim + 1..].iter().product();

                // one gradient buffer per input, in the same order as `prev`
                let mut pieces: Vec<Vec<f64>> = vec![Vec::new(); t.prev.len()];
                let mut cursor = 0;

                for _ in 0..outer {
                    for (i, p) in t.prev.iter().enumerate() {
                        let len = p.shape()[*dim] * inner;
                        // copy grad[cursor..cursor + len] onto the end of pieces[i]
                        // advance cursor by len
                        pieces[i].extend_from_slice(&grad[cursor..cursor + len]);
                        cursor += len;
                    }
                }
                debug_assert_eq!(cursor, grad.len());

                for (p, g) in t.prev.iter().zip(pieces) {
                    p.add_to_grad(g);
                }
            }

            // A cast does not change values, so its derivative is 1: the
            // gradient passes through unchanged.
            Op::Cast { from: _ } => {
                let t = tensor.inner.borrow();
                t.prev[0].add_to_grad(grad_values(&t));
            }
        }
    }
}

/// The gradient of a node in logical order. Backward visits a node only
/// after it got a gradient, so it is always there.
fn grad_values(t: &TensorImpl) -> Vec<f64> {
    t.grad
        .as_ref()
        .expect("backward: node has no gradient")
        .to_vec()
}

/// Reduces a gradient of shape `from` (an op's output) to shape `to` (one of
/// its inputs) by summing over the dimensions that broadcasting stretched.
fn sum_to_shape(grad: Vec<f64>, from: &[usize], to: &[usize]) -> Vec<f64> {
    if from == to {
        return grad;
    }
    // a plain tensor that records no graph: only its values are needed
    let mut g = crate::tensor(&grad, from).requires_grad(false);
    // 1. dimensions that broadcasting prepended: [3, 2] -> [2]
    for _ in 0..(from.len() - to.len()) {
        g = g.sum(Some(0), false);
    }
    // 2. dimensions that were 1 in the input and got stretched: [3, 2] -> [1, 2]
    for (d, &size) in to.iter().enumerate() {
        if size == 1 && g.shape()[d] > 1 {
            g = g.sum(Some(d as isize), true);
        }
    }
    debug_assert_eq!(g.shape(), to, "sum_to_shape: ended with the wrong shape");
    g.to_vec()
}
