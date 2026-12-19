//! Values of the activation functions (gradients are in
//! `crates/delta/tests/gradcheck.rs`).

use delta_nn::functional as F;
use delta_tensor::tensor;

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "got {got:?}, want {want:?}");
    }
}

#[test]
fn log_softmax_is_log_of_softmax() {
    let x = tensor(&[1., 2., 3., -1., 0., 4.], &[2, 3]);
    let want: Vec<f64> = F::softmax(x.clone(), -1).to_vec().iter().map(|v| v.ln()).collect();
    assert_close(&F::log_softmax(&x, Some(-1)).to_vec(), &want);
}

#[test]
fn log_softmax_rows_exponentiate_to_one() {
    let x = tensor(&[1., 2., 3., -1., 0., 4.], &[2, 3]);
    let y = F::log_softmax(&x, Some(1)).exp().sum(Some(1), false).to_vec();
    assert_close(&y, &[1., 1.]);
}

#[test]
fn log_softmax_is_stable_for_large_logits() {
    // e^1000 overflows: the max shift must keep this finite
    let x = tensor(&[1000., 0.], &[2]);
    let y = F::log_softmax(&x, Some(0)).to_vec();
    assert_close(&y, &[0., -1000.]);
}

#[test]
fn log_softmax_none_is_over_all_elements() {
    let x = tensor(&[1., 2., 3., 4.], &[2, 2]);
    let all = F::log_softmax(&x, None).to_vec();
    let flat = F::log_softmax(&x.reshape(&[4]), Some(0)).to_vec();
    assert_close(&all, &flat);
}

#[test]
fn sigmoid_values() {
    let y = F::sigmoid(tensor(&[0., 2., -2.], &[3])).to_vec();
    let s = |v: f64| 1. / (1. + (-v).exp());
    assert_close(&y, &[0.5, s(2.), s(-2.)]);
}

/// Sigmoid saves its output (detached) for the backward pass; saving the
/// output itself would be an `Rc` cycle and the graph would never be freed.
#[test]
fn sigmoid_graph_is_freed() {
    let x = tensor(&[-1., 0., 2.], &[3]).requires_grad(true);
    let y = F::sigmoid(x.clone());
    assert!(x.ref_count() > 1, "the graph should hold `x`");
    drop(y);
    assert_eq!(x.ref_count(), 1, "sigmoid's output node leaked");
}
