use crate::{Tensor, linalg, op::Op, tensor::tensor_data::TensorData};

/// Backward trait for backpropagation operation.
pub trait Backward {
    fn backward(&self, tensor: &Tensor);
}

/// `Backward` trait implemeted for `Op` where each operation has it's own
/// backpropagation operation.
impl Backward for Op {
    fn backward(&self, tensor: &Tensor) {
        match self {
            // Addition backward
            // 1.0 * grad for both previous tensors
            // d(a ± b)/da = 1, d(a ± b)/db = ±1, each reduced to that input's shape
            Op::Add | Op::Sub => {
                let t = tensor.inner.borrow();
                let grad = t.grad.clone().unwrap();
                let (a, b) = (&t._prev[0], &t._prev[1]);
                let sign = if matches!(self, Op::Sub) { -1.0 } else { 1.0 };
                let gb = grad.iter().map(|g| sign * g).collect();
                a.add_to_grad(sum_to_shape(grad, &tensor.shape, &a.shape));
                b.add_to_grad(sum_to_shape(gb, &tensor.shape, &b.shape));
            }

            // d(a * b)/da = b, d(a * b)/db = a, each taken at the output shape, then reduced
            Op::Mul => {
                let t = tensor.inner.borrow();
                let grad = t.grad.clone().unwrap();
                let (a, b) = (&t._prev[0], &t._prev[1]);
                let out = &tensor.shape;
                let a_vals = a.expand(out).item();
                let b_vals = b.expand(out).item();
                let ga = grad.iter().zip(&b_vals).map(|(g, bv)| g * bv).collect();
                let gb = grad.iter().zip(&a_vals).map(|(g, av)| g * av).collect();
                a.add_to_grad(sum_to_shape(ga, out, &a.shape));
                b.add_to_grad(sum_to_shape(gb, out, &b.shape));
            }

            // d(a / b)/da = 1 / b, d(a / b)/db = -a/b^2, each taken at the output shape, then reduced
            Op::Div => {
                let t = tensor.inner.borrow();
                let grad = t.grad.clone().unwrap();
                let (a, b) = (&t._prev[0], &t._prev[1]);
                let out = &tensor.shape;
                let a_vals = a.expand(out).item();
                let b_vals = b.expand(out).item();
                let ga = grad
                    .iter()
                    .zip(&b_vals)
                    .map(|(g, bv)| g * 1. / bv)
                    .collect();
                let gb = grad.iter().zip(&a_vals).zip(&b_vals).map(|((g, av), bv)| g * -av / bv.powi(2)).collect();
                a.add_to_grad(sum_to_shape(ga, out, &a.shape));
                b.add_to_grad(sum_to_shape(gb, out, &b.shape));
            }

            Op::Sum { dim, keepdim } => {
                let t = tensor.inner.borrow();
                let grad = t.grad.clone().unwrap();
                let prev = &t._prev[0];
                let prev_shape = prev.shape.clone();

                let back = match dim {
                    None => {
                        vec![grad[0]; prev.length()]
                    }
                    Some(dim) => {
                        let mut grad_tensor =
                            crate::tensor(&grad, &tensor.shape).requires_grad(false);

                        if !*keepdim {
                            let mut shape = prev_shape.clone();
                            shape[*dim] = 1;
                            grad_tensor = grad_tensor.reshape(&shape);
                        }

                        grad_tensor.expand(&prev_shape).item()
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
                let grad = t.grad.clone().unwrap();
                let prev = &t._prev[0];
                let prev_shape = prev.shape.clone();

                let mut back = match dim {
                    None => {
                        vec![grad[0]; prev.length()]
                    }
                    Some(dim) => {
                        let mut grad_tensor =
                            crate::tensor(&grad, &tensor.shape).requires_grad(false);

                        if !*keepdim {
                            let mut shape = prev_shape.clone();
                            shape[*dim] = 1;
                            grad_tensor = grad_tensor.reshape(&shape);
                        }

                        grad_tensor.expand(&prev_shape).item()
                    }
                };

                let scale = 1.0 / *count as f64;
                for g in back.iter_mut() {
                    *g *= scale;
                }

                prev.add_to_grad(back);
            }

            // Power backward
            // d(x^n)/dx * grad = n * x^(n-1) * grad
            Op::Pow(n) => {
                let t = tensor.inner.borrow();
                let n = *n;
                let data = t._prev[0].item();
                let grad = t.grad.clone().unwrap();
                t._prev[0].add_to_grad(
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
                let grad = t.grad.clone().unwrap();
                t._prev[0].add_to_grad(
                    _t.exp()
                        .item()
                        .iter()
                        .zip(grad)
                        .map(|(a, b)| a * b)
                        .collect(),
                );
            }

            // Matrix Multiplication backward
            // da = dc @ b.T
            // db = a.T @ dc
            Op::MatMul => {
                let t = tensor.inner.borrow();
                let d_c = Tensor::new(TensorData::from_f64(t.grad.clone().unwrap()), &tensor.shape)
                    .requires_grad(false);
                let a = t._prev[0].t();
                let b = t._prev[1].t();
                t._prev[0].add_to_grad(linalg::matmul(d_c.clone(), b).item());
                t._prev[1].add_to_grad(linalg::matmul(a, d_c).item());
            }

            // Cross Section Multiplication backward
            Op::Cross => {
                todo!();
            }

            // ReLU backward
            // d(relu)/dx = { 1 if x > 0 else 0 }
            Op::ReLU => {
                let t = tensor.inner.borrow();
                let mut prev = t._prev[0].inner.borrow_mut();
                let grad = prev.grad.as_mut().unwrap();
                let outer_grad = t.grad.clone().unwrap();
                for (i, (g, og)) in grad.iter_mut().zip(outer_grad).enumerate() {
                    *g = if t.data[i] > 0.0 { 1.0 * og } else { 0.0 }
                }
            }

            // Sigmoid backward
            // sigmoid function:        1 / (1 + exp(-x))
            // dx(sigmoid) function:    exp(-x) / (1 + exp(-x))^2
            Op::Sigmoid => {
                let t = tensor.inner.borrow();
                let sigmoid: Vec<f64> = t.data.clone();
                let grad = t.grad.clone().unwrap();
                let dx = grad
                    .iter()
                    .zip(sigmoid)
                    .map(|(a, b)| a * (b * (1. - b)))
                    .collect();
                t._prev[0].add_to_grad(dx);
            }

            Op::Softmax(x, _) => {
                let t = tensor.inner.borrow();
                let n = x.length();
                let s = x.item();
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
                t._prev[0].add_to_grad(a.item());
            }
            Op::Cat { dim } => {
                let t = tensor.inner.borrow();
                let shape = &tensor.shape;
                let grad = t.grad.clone().unwrap();

                let outer = shape[..*dim].iter().product();
                let inner: usize = shape[*dim + 1..].iter().product();

                // one gradient buffer per input, in the same order as `_prev`
                let mut pieces: Vec<Vec<f64>> = vec![Vec::new(); t._prev.len()];
                let mut cursor = 0;

                for _ in 0..outer {
                    for (i, p) in t._prev.iter().enumerate() {
                        let len = p.shape[*dim] * inner;
                        // copy grad[cursor..cursor + len] onto the end of pieces[i]
                        // advance cursor by len
                        pieces[i].extend_from_slice(&grad[cursor..cursor + len]);
                        cursor += len;
                    }
                }
                debug_assert_eq!(cursor, grad.len());

                for (p, g) in t._prev.iter().zip(pieces) {
                    p.add_to_grad(g);
                }
            }
        }
    }
}

/// Reduces a gradient of shape `from` (an op's output) to shape `to` (one of
/// its inputs) by summing over the dimensions that broadcasting stretched.
fn sum_to_shape(grad: Vec<f64>, from: &[usize], to: &[usize]) -> Vec<f64> {
    if from == to {
        return grad;
    }
    let mut g = crate::tensor(&grad, from);
    // 1. dimensions that broadcasting prepended: [3, 2] -> [2]
    for _ in 0..(from.len() - to.len()) {
        g = g.sum(Some(0), false);
    }
    // 2. dimensions that were 1 in the input and got stretched: [3, 2] -> [1, 2]
    for (d, &size) in to.iter().enumerate() {
        if size == 1 && g.shape[d] > 1 {
            g = g.sum(Some(d), true);
        }
    }
    debug_assert_eq!(g.shape, to, "sum_to_shape: ended with the wrong shape");
    g.item()
}
