//! Gradient checks: compare autograd gradients with central finite differences.
//!
//! Every test builds a function `f(inputs) -> Tensor` out of library ops and
//! asks `gradcheck` to verify d(sum(w * f(inputs)))/d(input) for every input
//! element. The fixed weights `w` make the upstream gradient non-uniform, so a
//! backward rule that ignores its incoming gradient cannot pass by accident.

use delta_nn::{
    MSELoss,
    criterions::{CrossEntropyLoss, Reduction},
    functional as F,
};
use delta_tensor::{Tensor, tensor};

const EPS: f64 = 1e-6;
const TOL: f64 = 1e-5;

/// Deterministic, varied, never-zero weights used to reduce `f`'s output to a scalar.
fn weights(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| ((k * 7 % 11) as f64 - 5.0) * 0.37 + 0.1)
        .collect()
}

/// Builds fresh leaf tensors (fresh `Rc`s, zeroed grads) from raw inputs.
fn leaves(inputs: &[(Vec<f64>, Vec<usize>)]) -> Vec<Tensor> {
    inputs.iter().map(|(d, s)| tensor(d, s)).collect()
}

/// Runs `f` and reduces its output to a scalar with the fixed weights.
fn eval(f: &impl Fn(&[Tensor]) -> Tensor, xs: &[Tensor]) -> Tensor {
    let y = f(xs);
    let w = tensor(&weights(y.numel()), &y.shape());
    (y * w).sum(None, false)
}

/// Checks the autograd gradient of every input element against
/// `(L(x + eps) - L(x - eps)) / 2eps`, where `L = sum(w * f(x))`.
///
/// Panics with a list of every mismatching element.
fn gradcheck(f: impl Fn(&[Tensor]) -> Tensor, inputs: &[(Vec<f64>, Vec<usize>)]) {
    // analytic
    let xs = leaves(inputs);
    eval(&f, &xs).backward();
    // ops must never modify their inputs (forward or backward)
    for (i, (x, (data, _))) in xs.iter().zip(inputs).enumerate() {
        assert_eq!(
            &x.to_vec(),
            data,
            "input {i} was modified by `f` or backward"
        );
    }
    let analytic: Vec<Vec<f64>> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            x.grad()
                .unwrap_or_else(|| panic!("input {i} has no grad"))
                .to_vec()
        })
        .collect();

    // numeric
    let mut errors = vec![];
    for (i, (data, _)) in inputs.iter().enumerate() {
        for j in 0..data.len() {
            let at = |delta: f64| {
                let mut perturbed = inputs.to_vec();
                perturbed[i].0[j] += delta;
                eval(&f, &leaves(&perturbed)).to_vec()[0]
            };
            let numeric = (at(EPS) - at(-EPS)) / (2.0 * EPS);
            let a = analytic[i][j];
            let rel = (a - numeric).abs() / 1f64.max(a.abs()).max(numeric.abs());
            if !(rel < TOL) {
                errors.push(format!(
                    "  input {i}[{j}]: autograd {a:.6}, numeric {numeric:.6}"
                ));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "gradient mismatch:\n{}",
        errors.join("\n")
    );
}

fn input(data: &[f64], shape: &[usize]) -> (Vec<f64>, Vec<usize>) {
    (data.to_vec(), shape.to_vec())
}

// ---------------------------------------------------------------- elementwise

#[test]
fn add() {
    gradcheck(
        |x| x[0].clone() + x[1].clone(),
        &[input(&[1., -2., 3.], &[3]), input(&[0.5, 4., -1.], &[3])],
    );
}

#[test]
fn sub() {
    gradcheck(
        |x| x[0].clone() - x[1].clone(),
        &[input(&[1., -2., 3.], &[3]), input(&[0.5, 4., -1.], &[3])],
    );
}

#[test]
fn mul() {
    gradcheck(
        |x| x[0].clone() * x[1].clone(),
        &[input(&[1., -2., 3.], &[3]), input(&[0.5, 4., -1.], &[3])],
    );
}

#[test]
fn div() {
    gradcheck(
        |x| x[0].clone() / x[1].clone(),
        &[input(&[1., -2., 3.], &[3]), input(&[0.5, 4., -1.5], &[3])],
    );
}

#[test]
fn pow_2() {
    gradcheck(|x| x[0].clone().pow(2.), &[input(&[1.5, -2., 3.], &[3])]);
}

#[test]
fn pow_3() {
    gradcheck(|x| x[0].clone().pow(3.), &[input(&[1.5, -2., 0.7], &[3])]);
}

#[test]
fn pow_neg_1() {
    gradcheck(|x| x[0].clone().pow(-1.), &[input(&[1.5, -2., 0.7], &[3])]);
}

#[test]
fn pow_fractional() {
    gradcheck(|x| x[0].clone().pow(1.5), &[input(&[1.5, 2., 0.7], &[3])]);
}

#[test]
fn sqrt() {
    gradcheck(|x| x[0].clone().sqrt(), &[input(&[1.5, 4., 0.7], &[3])]);
}

#[test]
fn exp() {
    gradcheck(|x| x[0].exp(), &[input(&[0.5, -1., 2.], &[3])]);
}

#[test]
fn log() {
    gradcheck(|x| x[0].log(), &[input(&[0.5, 1., 2.5], &[3])]);
}

#[test]
fn log2() {
    gradcheck(|x| x[0].log2(), &[input(&[0.5, 1., 2.5], &[3])]);
}

#[test]
fn log10() {
    gradcheck(|x| x[0].log10(), &[input(&[0.5, 1., 2.5], &[3])]);
}

#[test]
fn log_of_product() {
    // log(a * b): the gradient flows through log into both factors
    gradcheck(
        |x| (x[0].clone() * x[1].clone()).log(),
        &[input(&[0.5, 1.5, 2.], &[3]), input(&[2., 0.7, 1.2], &[3])],
    );
}

#[test]
fn log_of_transpose() {
    gradcheck(
        |x| x[0].t().log(),
        &[input(&[0.5, 1., 1.5, 2., 2.5, 3.], &[2, 3])],
    );
}

#[test]
fn neg() {
    gradcheck(|x| -x[0].clone(), &[input(&[1., -2., 3.], &[3])]);
}

#[test]
fn scalar_mul() {
    gradcheck(|x| x[0].clone() * 0.5, &[input(&[1., -2., 3.], &[3])]);
}

#[test]
fn scalar_add() {
    // d(x + c)/dx = 1; also guards against the op corrupting `x`
    gradcheck(
        |x| (x[0].clone() + 1.0) * x[1].clone(),
        &[input(&[1., -2., 3.], &[3]), input(&[0.5, 4., -1.], &[3])],
    );
}

#[test]
fn add_assign_scalar() {
    gradcheck(
        |x| {
            let mut y = x[0].clone();
            y += 2.0;
            y * x[1].clone()
        },
        &[input(&[1., -2., 3.], &[3]), input(&[0.5, 4., -1.], &[3])],
    );
}

#[test]
fn add_assign_rebinds() {
    let x = delta_tensor::tensor(&[1., 2.], &[2]);
    let mut y = x.clone();
    y += 1.0;
    assert_eq!(x.to_vec(), vec![1., 2.]); // the original is untouched
    assert_eq!(y.to_vec(), vec![2., 3.]);
}

// --------------------------------------------------------------- broadcasting

#[test]
fn add_broadcast_rhs() {
    // [3, 2] + [2]: the bias-like operand must receive the sum over rows
    gradcheck(
        |x| x[0].clone() + x[1].clone(),
        &[
            input(&[1., 2., 3., 4., 5., 6.], &[3, 2]),
            input(&[0.5, -0.5], &[2]),
        ],
    );
}

#[test]
fn add_broadcast_lhs() {
    // [2] + [3, 2]: same as above with the small operand on the left
    gradcheck(
        |x| x[0].clone() + x[1].clone(),
        &[
            input(&[0.5, -0.5], &[2]),
            input(&[1., 2., 3., 4., 5., 6.], &[3, 2]),
        ],
    );
}

#[test]
fn mul_broadcast() {
    gradcheck(
        |x| x[0].clone() * x[1].clone(),
        &[
            input(&[1., 2., 3., 4., 5., 6.], &[3, 2]),
            input(&[0.5, -1.5], &[2]),
        ],
    );
}

// ----------------------------------------------------------------- reductions

#[test]
fn sum_all() {
    gradcheck(
        |x| x[0].sum(None, false),
        &[input(&[1., 2., 3., 4., 5., 6.], &[2, 3])],
    );
}

// min / max: inputs have no ties, so the function is smooth around them

#[test]
fn max_all() {
    gradcheck(
        |x| x[0].max(None, false),
        &[input(&[1., 3.5, -2., 2.], &[2, 2])],
    );
}

#[test]
fn min_all() {
    gradcheck(
        |x| x[0].min(None, false),
        &[input(&[1., 3.5, -2., 2.], &[2, 2])],
    );
}

#[test]
fn max_dim0() {
    gradcheck(
        |x| x[0].max(Some(0), false),
        &[input(&[3., -1., 4., 1., 5., -9.], &[2, 3])],
    );
}

#[test]
fn min_neg_dim_keepdim() {
    gradcheck(
        |x| x[0].min(Some(-1), true),
        &[input(&[3., -1., 4., 1., 5., -9.], &[2, 3])],
    );
}

#[test]
fn max_middle_dim_3d() {
    gradcheck(
        |x| x[0].max(Some(1), false),
        &[input(&[5., 2., 7., 1., 3., 8., 4., 6.], &[2, 2, 2])],
    );
}

#[test]
fn max_of_product() {
    gradcheck(
        |x| (x[0].clone() * x[1].clone()).max(Some(1), false),
        &[
            input(&[1., 2., 3., 4.], &[2, 2]),
            input(&[0.5, -1., 2., 0.3], &[2, 2]),
        ],
    );
}

#[test]
fn sum_neg_dim() {
    gradcheck(
        |x| x[0].sum(Some(-1), false),
        &[input(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2])],
    );
}

#[test]
fn mean_neg_dim_keepdim() {
    gradcheck(
        |x| x[0].mean(Some(-2), true),
        &[input(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2])],
    );
}

#[test]
fn sum_dim0() {
    gradcheck(
        |x| x[0].sum(Some(0), false),
        &[input(&[1., 2., 3., 4., 5., 6.], &[2, 3])],
    );
}

#[test]
fn sum_dim1_keepdim() {
    gradcheck(
        |x| x[0].sum(Some(1), true),
        &[input(&[1., 2., 3., 4., 5., 6.], &[2, 3])],
    );
}

#[test]
fn mean_all() {
    gradcheck(
        |x| x[0].mean(None, false),
        &[input(&[1., 2., 3., 4., 5., 6.], &[2, 3])],
    );
}

#[test]
fn mean_dim1() {
    gradcheck(
        |x| x[0].mean(Some(1), false),
        &[input(&[1., 2., 3., 4., 5., 6.], &[2, 3])],
    );
}

// --------------------------------------------------------------------- linalg

#[test]
fn matmul() {
    gradcheck(
        |x| delta_tensor::matmul(&x[0], &x[1]),
        &[
            input(&[1., -2., 3., 0.5, 4., -1.], &[2, 3]),
            input(
                &[0.3, 1., -0.7, 2., 1.5, -0.2, 0.9, 0.4, -1.1, 0.6, 0.8, -0.5],
                &[3, 4],
            ),
        ],
    );
}

#[test]
fn cat() {
    // `Linear` appends its bias column with `cat`, so gradients must flow through it
    gradcheck(
        |x| Tensor::cat(&[x[0].clone(), x[1].clone()], 1),
        &[input(&[1., 2., 3., 4.], &[2, 2]), input(&[5., 6.], &[2, 1])],
    );
}

// ---------------------------------------------------------------- activations

#[test]
fn relu() {
    // no element at 0, where relu is not differentiable
    gradcheck(
        |x| F::relu(x[0].clone()),
        &[input(&[-1.5, 2., -0.3, 0.8], &[4])],
    );
}

#[test]
fn sigmoid() {
    gradcheck(
        |x| F::sigmoid(x[0].clone()),
        &[input(&[-1.5, 0., 0.3, 2.], &[4])],
    );
}

// --------------------------------------------------------------------- losses

#[test]
fn mse_loss() {
    gradcheck(
        |x| MSELoss::default().measure(x[0].clone(), x[1].clone()),
        &[
            input(&[1., 2., 3., 4.], &[4]),
            input(&[0.5, 2.5, 2., 5.], &[4]),
        ],
    );
}

// --------------------------------------------------------------------- engine

#[test]
fn shared_node() {
    // `h` feeds two consumers; its gradient must be propagated exactly once
    gradcheck(
        |x| {
            let h = x[0].clone() * x[1].clone();
            h.clone() + h
        },
        &[input(&[3., -1.], &[2]), input(&[4., 2.], &[2])],
    );
}

#[test]
fn diamond() {
    // a -> (exp, a*a) -> add: two different paths from the same leaf
    gradcheck(
        |x| x[0].exp() + x[0].clone() * x[0].clone(),
        &[input(&[0.5, -1., 1.2], &[3])],
    );
}

#[test]
fn two_layer_mlp() {
    // relu(x @ W1) @ W2: the first layer's weights must get a gradient
    gradcheck(
        |x| {
            let h = F::relu(delta_tensor::matmul(&x[0], &x[1]));
            delta_tensor::matmul(&h, &x[2])
        },
        &[
            input(&[1., -2., 0.5, 3., 1., -1.], &[2, 3]),
            input(&[0.4, -0.3, 0.8, 0.2, -0.6, 0.5], &[3, 2]),
            input(&[1.1, -0.7], &[2, 1]),
        ],
    );
}

// ---- views: each view is its own graph node sharing the input's storage ----

const M23: [f64; 6] = [1., -2., 0.5, 3., 1.5, -1.];

#[test]
fn transpose_view() {
    // the transposed gradient has to land back in the input's own layout
    gradcheck(|x| x[0].t(), &[input(&M23, &[2, 3])]);
}

#[test]
fn transpose_3d() {
    gradcheck(
        |x| x[0].transpose(0, 2),
        &[input(
            &[1., -2., 0.5, 3., 1.5, -1., 0.2, 0.7, -0.4, 2., -1.2, 0.9],
            &[2, 3, 2],
        )],
    );
}

#[test]
fn view_and_original() {
    // the input is used directly and through a view in one expression
    gradcheck(
        |x| x[0].t().t() * x[0].clone() + x[0].view(&[3, 2]).view(&[2, 3]),
        &[input(&M23, &[2, 3])],
    );
}

#[test]
fn expand_view() {
    gradcheck(|x| x[0].expand(&[4, 3]), &[input(&[1., -2., 0.5], &[1, 3])]);
}

#[test]
fn reshape_of_transpose() {
    // not contiguous: reshape copies, and the original must stay untouched
    gradcheck(|x| x[0].t().reshape(&[6]), &[input(&M23, &[2, 3])]);
}

#[test]
fn squeeze_unsqueeze() {
    gradcheck(
        |x| x[0].unsqueeze(0).squeeze(&[]) * x[0].clone(),
        &[input(&M23, &[2, 3])],
    );
}

#[test]
fn transpose_matmul() {
    // x^T @ x through a real non-contiguous operand
    gradcheck(
        |x| delta_tensor::matmul(&x[0].t(), &x[0]),
        &[input(&M23, &[2, 3])],
    );
}

// ── cross entropy (gradient w.r.t. the logits; targets are constants) ────

#[test]
fn cross_entropy_class_indices() {
    gradcheck(
        |x| CrossEntropyLoss::new(None, None).measure(x[0].clone(), tensor(&[2., 0., 1.], &[3])),
        &[input(&[1., 2., 3., 1., 0., -1., 0.5, -0.5, 0.2], &[3, 3])],
    );
}

#[test]
fn cross_entropy_mean_soft_targets() {
    let p = [0.1, 0.2, 0.7, 0.5, 0.5, 0.0];
    gradcheck(
        |x| CrossEntropyLoss::default().measure(x[0].clone(), tensor(&p, &[2, 3])),
        &[input(&[1., 2., 3., 1., 0., -1.], &[2, 3])],
    );
}

#[test]
fn cross_entropy_weighted_mean() {
    gradcheck(
        |x| {
            let w = tensor(&[0.2, 0.3, 0.5], &[3]);
            CrossEntropyLoss::new(Some(Reduction::MEAN), Some(w))
                .measure(x[0].clone(), tensor(&[2., 1.], &[2]))
        },
        &[input(&[1., 2., 3., 1., 0., -1.], &[2, 3])],
    );
}

#[test]
fn cross_entropy_after_linear_layer() {
    // logits = x @ W: the gradient reaches W through the loss
    gradcheck(
        |x| {
            let inp = tensor(&[1., -1., 0.5, 2.], &[2, 2]);
            let logits = delta_tensor::matmul(&inp, &x[0]);
            CrossEntropyLoss::default().measure(logits, tensor(&[0., 2.], &[2]))
        },
        &[input(&[0.1, -0.2, 0.3, 0.4, 0.5, -0.6], &[2, 3])],
    );
}

// ------------------------------------------------------------ GradFn refactor

#[test]
fn matmul_batched() {
    // a: [2, 2, 3] @ b: [3, 2]; db sums over the batch
    gradcheck(
        |x| delta_tensor::matmul(&x[0], &x[1]),
        &[
            input(
                &[1., -2., 3., 0.5, 4., -1., 2., 0., -1.5, 1., 1., 3.],
                &[2, 2, 3],
            ),
            input(&[0.5, -1., 2., 1., -0.5, 3.], &[3, 2]),
        ],
    );
}

#[test]
fn cross_1d() {
    gradcheck(
        |x| delta_tensor::cross(&x[0], &x[1]),
        &[input(&[0.6, -2.5, 1.8], &[3]), input(&[1.2, -0.4, -3.], &[3])],
    );
}

#[test]
fn cross_broadcast() {
    gradcheck(
        |x| delta_tensor::cross(&x[0], &x[1]),
        &[
            input(&[0.6, -2.5, 1.8, 1., 2., -3.], &[2, 3]),
            input(&[1.2, -0.4, -3.], &[1, 3]),
        ],
    );
}

#[test]
fn softmax_last_dim() {
    gradcheck(|x| F::softmax(x[0].clone(), -1), &[input(&M23, &[2, 3])]);
}

#[test]
fn softmax_dim0() {
    gradcheck(|x| F::softmax(x[0].clone(), 0), &[input(&M23, &[2, 3])]);
}

#[test]
fn softmax_3d_middle_dim() {
    gradcheck(
        |x| F::softmax(x[0].clone(), 1),
        &[input(
            &[1., -2., 3., 0.5, 4., -1., 2., 0., -1.5, 1., 1., 3.],
            &[2, 3, 2],
        )],
    );
}

#[test]
fn cat_three_dim0() {
    gradcheck(
        |x| Tensor::cat(&[x[0].clone(), x[1].clone(), x[2].clone()], 0),
        &[
            input(&[1., 2., 3.], &[1, 3]),
            input(&[4., -5., 6., 0.5, 1., -1.], &[2, 3]),
            input(&[7., 8., -9.], &[1, 3]),
        ],
    );
}

// ------------------------------------------------------------ trig, sign

#[test]
fn sin() {
    gradcheck(|x| x[0].sin(), &[input(&M23, &[2, 3])]);
}

#[test]
fn cos() {
    gradcheck(|x| x[0].cos(), &[input(&M23, &[2, 3])]);
}

#[test]
fn tan() {
    // away from the poles at ±pi/2
    gradcheck(|x| x[0].tan(), &[input(&[0.3, -1.2, 0.9, 1.4, -0.1, 0.], &[2, 3])]);
}

#[test]
fn sin_free_function_of_transpose() {
    gradcheck(|x| delta_tensor::sin(&x[0].t()), &[input(&M23, &[2, 3])]);
}

#[test]
fn sign_has_zero_gradient() {
    // inputs away from 0, where sign is flat
    gradcheck(|x| x[0].sign() * x[0].clone(), &[input(&M23, &[2, 3])]);
}

#[test]
fn deg2rad_rad2deg() {
    gradcheck(
        |x| delta_tensor::deg2rad(&x[0]) * delta_tensor::rad2deg(&x[1]),
        &[input(&[30., -45., 90.], &[3]), input(&[0.5, 1., -2.], &[3])],
    );
}

// ------------------------------------------------------------ log_softmax

#[test]
fn log_softmax_last_dim() {
    gradcheck(|x| F::log_softmax(&x[0], Some(-1)), &[input(&M23, &[2, 3])]);
}

#[test]
fn log_softmax_dim0() {
    gradcheck(|x| F::log_softmax(&x[0], Some(0)), &[input(&M23, &[2, 3])]);
}

#[test]
fn log_softmax_all() {
    gradcheck(|x| F::log_softmax(&x[0], None), &[input(&M23, &[2, 3])]);
}

#[test]
fn sigmoid_of_product() {
    // sigmoid saves its output: check the chain through it as well
    gradcheck(
        |x| F::sigmoid(x[0].clone() * x[1].clone()),
        &[input(&M23, &[2, 3]), input(&[0.5, -1., 2.], &[3])],
    );
}

#[test]
fn exp_twice() {
    // exp saves its output: exp(exp(x)) uses two saved outputs
    gradcheck(|x| x[0].exp().exp(), &[input(&[0.1, -0.5, 0.3], &[3])]);
}
