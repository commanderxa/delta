//! Gradient checks: compare autograd gradients with central finite differences.
//!
//! Every test builds a function `f(inputs) -> Tensor` out of library ops and
//! asks `gradcheck` to verify d(sum(w * f(inputs)))/d(input) for every input
//! element. The fixed weights `w` make the upstream gradient non-uniform, so a
//! backward rule that ignores its incoming gradient cannot pass by accident.

use delta_nn::{MSELoss, functional as F};
use delta_tensor::{Tensor, linalg, tensor};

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
        assert_eq!(&x.to_vec(), data, "input {i} was modified by `f` or backward");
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
    gradcheck(|x| x[0].clone().pow(2), &[input(&[1.5, -2., 3.], &[3])]);
}

#[test]
fn pow_3() {
    gradcheck(|x| x[0].clone().pow(3), &[input(&[1.5, -2., 0.7], &[3])]);
}

#[test]
fn pow_neg_1() {
    gradcheck(|x| x[0].clone().pow(-1), &[input(&[1.5, -2., 0.7], &[3])]);
}

#[test]
fn exp() {
    gradcheck(|x| x[0].exp(), &[input(&[0.5, -1., 2.], &[3])]);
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
        |x| linalg::matmul(x[0].clone(), x[1].clone()),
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
            let h = F::relu(linalg::matmul(x[0].clone(), x[1].clone()));
            linalg::matmul(h, x[2].clone())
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
        |x| linalg::matmul(x[0].t(), x[0].clone()),
        &[input(&M23, &[2, 3])],
    );
}
