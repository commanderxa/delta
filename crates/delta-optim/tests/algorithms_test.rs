//! Adagrad, RMSProp, Adam, AdamW and Lion: single steps checked against their
//! formulas by hand, edge cases, and that each one minimizes a quadratic.
//!
//! To give a parameter `w` a chosen gradient `g`, the tests backpropagate
//! `sum(w * g)`, whose gradient with respect to `w` is exactly `g`.

use delta_nn::Parameter;
use delta_optim::{Adagrad, Adam, AdamW, LION, Optim, RMSProp};
use delta_tensor::{DType, ones_with, tensor};

fn param(values: &[f64]) -> Parameter {
    Parameter(tensor(values, &[values.len()]))
}

/// Sets `w.grad()` to `g` (dropping any old gradient) and takes one step.
fn step_with_grad(optim: &mut impl Optim, w: &Parameter, g: &[f64]) {
    optim.zero_grad();
    (w.0.clone() * tensor(g, &[g.len()])).sum(None, false).backward();
    optim.step();
}

fn assert_close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < tol, "got {got:?}, want {want:?}");
    }
}

/// Minimizes `sum((w - 3)²)` from `w = 0` and returns `w`.
fn minimize_quadratic(make: impl FnOnce(Vec<Parameter>) -> Box<dyn Optim>, steps: usize) -> Vec<f64> {
    let w = param(&[0., 0.]);
    let mut optim = make(vec![w.clone()]);
    for _ in 0..steps {
        optim.zero_grad();
        (w.0.clone() - 3.0_f64).pow(2.).sum(None, false).backward();
        optim.step();
    }
    w.to_vec()
}

// ---- Adam ----

/// After bias correction the first step has `m̂ = g` and `v̂ = g²`, so every
/// element moves by `lr · g/|g|`: exactly `lr`, whatever the gradient's size.
#[test]
fn adam_first_step_moves_each_element_by_lr() {
    let w = param(&[1., 1., 1.]);
    let mut optim = Adam::new(vec![w.clone()], 0.1, (0.9, 0.999));
    step_with_grad(&mut optim, &w, &[3., -0.5, 1000.]);
    assert_close(&w.to_vec(), &[0.9, 1.1, 0.9], 1e-6);
}

/// Regression test: `v` used `g` instead of `g²`, so a negative gradient
/// made `v` negative and `√v̂` NaN, which then spread to every parameter.
#[test]
fn adam_negative_gradients_stay_finite() {
    let w = param(&[1., 2.]);
    let mut optim = Adam::new(vec![w.clone()], 0.01, (0.9, 0.999));
    for _ in 0..5 {
        step_with_grad(&mut optim, &w, &[-1., -2.]);
    }
    assert!(w.to_vec().iter().all(|x| x.is_finite()), "{:?}", w.to_vec());
    // a negative gradient means the loss falls as w grows: w must increase
    assert!(w.to_vec()[0] > 1. && w.to_vec()[1] > 2.);
}

/// Two steps worked out with the formulas from the doc comment.
#[test]
fn adam_two_steps_match_the_formula() {
    let (lr, b1, b2, eps) = (0.1, 0.9, 0.999, 1e-8);
    let w = param(&[0.]);
    let mut optim = Adam::new(vec![w.clone()], lr, (b1, b2));
    step_with_grad(&mut optim, &w, &[2.]);
    step_with_grad(&mut optim, &w, &[-1.]);

    let (mut m, mut v, mut p) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (t, g) in [(1, 2.0_f64), (2, -1.0)] {
        m = b1 * m + (1. - b1) * g;
        v = b2 * v + (1. - b2) * g * g;
        let m_hat = m / (1. - b1.powi(t));
        let v_hat = v / (1. - b2.powi(t));
        p -= lr * m_hat / (v_hat.sqrt() + eps);
    }
    assert_close(&w.to_vec(), &[p], 1e-12);
}

#[test]
fn adam_maximize_climbs_the_gradient() {
    let w = param(&[1.]);
    let mut optim = Adam::new(vec![w.clone()], 0.1, (0.9, 0.999));
    optim.maximize();
    step_with_grad(&mut optim, &w, &[2.]);
    assert_close(&w.to_vec(), &[1.1], 1e-6);
}

/// The bias correction counts steps per parameter: one that gets its
/// first gradient late still takes a full first step of `lr`.
#[test]
fn adam_counts_steps_per_parameter() {
    let a = param(&[0.]);
    let b = param(&[0.]);
    let mut optim = Adam::new(vec![a.clone(), b.clone()], 0.1, (0.9, 0.999));
    for _ in 0..3 {
        // only `a` is in the loss: `b` has no gradient and must not move
        step_with_grad(&mut optim, &a, &[1.]);
        assert_eq!(b.to_vec(), vec![0.]);
    }
    step_with_grad(&mut optim, &b, &[1.]);
    assert_close(&b.to_vec(), &[-0.1], 1e-6);
}

#[test]
fn adam_keeps_the_parameter_dtype() {
    let w = Parameter(ones_with(&[2], DType::F32));
    let mut optim = Adam::new(vec![w.clone()], 0.5, (0.9, 0.999));
    step_with_grad(&mut optim, &w, &[1., -1.]);
    assert_eq!(w.0.dtype(), DType::F32);
    assert_close(&w.to_vec(), &[0.5, 1.5], 1e-6);
}

// ---- AdamW ----

/// With a zero gradient the Adam part is `0 / (0 + ε) = 0`: only the decay
/// acts, `p · (1 - lr·λ)`.
#[test]
fn adamw_decay_alone_shrinks_the_parameter() {
    let w = param(&[2., -4.]);
    let mut optim = AdamW::new(vec![w.clone()], 0.1, (0.9, 0.999), 0.5);
    step_with_grad(&mut optim, &w, &[0., 0.]);
    assert_close(&w.to_vec(), &[1.9, -3.8], 1e-12);
}

/// Decay pulls toward 0 also when maximizing: it is not part of the
/// gradient, so flipping the direction must not turn it into growth.
#[test]
fn adamw_decay_shrinks_also_when_maximizing() {
    let w = param(&[2.]);
    let mut optim = AdamW::new(vec![w.clone()], 0.1, (0.9, 0.999), 0.5);
    optim.maximize();
    step_with_grad(&mut optim, &w, &[0.]);
    assert_close(&w.to_vec(), &[1.9], 1e-12);
}

/// Decay uses the parameter before this step's Adam update.
#[test]
fn adamw_step_is_decay_plus_adam() {
    let w = param(&[2.]);
    let mut optim = AdamW::new(vec![w.clone()], 0.1, (0.9, 0.999), 0.5);
    step_with_grad(&mut optim, &w, &[3.]);
    // 2·(1 - 0.05) - 0.1 (Adam's first step: lr in the gradient's sign)
    assert_close(&w.to_vec(), &[1.8], 1e-6);
}

#[test]
fn adamw_without_decay_is_adam() {
    let a = param(&[1., -1.]);
    let b = param(&[1., -1.]);
    let mut adam = Adam::new(vec![a.clone()], 0.05, (0.8, 0.99));
    let mut adamw = AdamW::new(vec![b.clone()], 0.05, (0.8, 0.99), 0.);
    for g in [[1., -2.], [0.5, 3.], [-1., 1.]] {
        step_with_grad(&mut adam, &a, &g);
        step_with_grad(&mut adamw, &b, &g);
    }
    assert_close(&a.to_vec(), &b.to_vec(), 1e-12);
}

// ---- Adagrad ----

/// `s = 4` after the first step, then `s = 5`.
#[test]
fn adagrad_two_steps_match_the_formula() {
    let w = param(&[0.]);
    let mut optim = Adagrad::new(vec![w.clone()], 0.1);
    step_with_grad(&mut optim, &w, &[2.]);
    // 0.1 · 2 / √4
    assert_close(&w.to_vec(), &[-0.1], 1e-9);
    step_with_grad(&mut optim, &w, &[1.]);
    assert_close(&w.to_vec(), &[-0.1 - 0.1 / 5.0_f64.sqrt()], 1e-9);
}

/// The step size only shrinks: the same gradient moves `w` less each time.
#[test]
fn adagrad_steps_shrink() {
    let w = param(&[0.]);
    let mut optim = Adagrad::new(vec![w.clone()], 0.1);
    let mut last = 0.;
    let mut last_step = f64::INFINITY;
    for _ in 0..5 {
        step_with_grad(&mut optim, &w, &[1.]);
        let now = w.to_vec()[0];
        let step = last - now;
        assert!(step > 0. && step < last_step);
        (last, last_step) = (now, step);
    }
}

#[test]
fn adagrad_maximize_climbs_the_gradient() {
    let w = param(&[0.]);
    let mut optim = Adagrad::new(vec![w.clone()], 0.1);
    optim.maximize();
    step_with_grad(&mut optim, &w, &[2.]);
    assert_close(&w.to_vec(), &[0.1], 1e-9);
}

// ---- RMSProp ----

/// Two steps worked out with the formula from the doc comment.
#[test]
fn rmsprop_two_steps_match_the_formula() {
    let (lr, beta, eps) = (0.01, 0.9, 1e-8);
    let w = param(&[0.]);
    let mut optim = RMSProp::new(vec![w.clone()], lr, beta);
    step_with_grad(&mut optim, &w, &[2.]);
    step_with_grad(&mut optim, &w, &[-1.]);

    let (mut v, mut p) = (0.0_f64, 0.0_f64);
    for g in [2.0_f64, -1.] {
        v = beta * v + (1. - beta) * g * g;
        p -= lr * g / (v.sqrt() + eps);
    }
    assert_close(&w.to_vec(), &[p], 1e-12);
}

/// No bias correction: `v = (1-β)·g²` after one step, so the first step is
/// `lr / √(1-β)` whatever the gradient's size (10·lr for β = 0.99).
#[test]
fn rmsprop_first_step_is_lr_over_sqrt_one_minus_beta() {
    let w = param(&[1., 1.]);
    let mut optim = RMSProp::new(vec![w.clone()], 0.01, 0.99);
    step_with_grad(&mut optim, &w, &[3., -1000.]);
    assert_close(&w.to_vec(), &[0.9, 1.1], 1e-6);
}

/// The difference from Adagrad: with a constant gradient Adagrad's sum
/// grows and its steps keep shrinking, while RMSProp's average settles at
/// `g²` and its steps settle at `lr`.
#[test]
fn rmsprop_steps_do_not_vanish_like_adagrad() {
    let a = param(&[0.]);
    let r = param(&[0.]);
    let mut adagrad = Adagrad::new(vec![a.clone()], 0.01);
    let mut rmsprop = RMSProp::new(vec![r.clone()], 0.01, 0.9);
    let (mut a_last, mut r_last) = (0., 0.);
    let (mut a_step, mut r_step) = (0., 0.);
    for _ in 0..200 {
        step_with_grad(&mut adagrad, &a, &[1.]);
        step_with_grad(&mut rmsprop, &r, &[1.]);
        (a_step, r_step) = (a_last - a.to_vec()[0], r_last - r.to_vec()[0]);
        (a_last, r_last) = (a.to_vec()[0], r.to_vec()[0]);
    }
    // Adagrad: lr / √200 ≈ 0.0007; RMSProp: lr (v has converged to 1)
    assert!(a_step < 0.001, "{a_step}");
    assert!((r_step - 0.01).abs() < 1e-6, "{r_step}");
}

#[test]
fn rmsprop_maximize_climbs_the_gradient() {
    let w = param(&[0.]);
    let mut optim = RMSProp::new(vec![w.clone()], 0.01, 0.99);
    optim.maximize();
    step_with_grad(&mut optim, &w, &[2.]);
    assert_close(&w.to_vec(), &[0.1], 1e-6);
}

#[test]
fn rmsprop_keeps_the_parameter_dtype() {
    let w = Parameter(ones_with(&[2], DType::F32));
    let mut optim = RMSProp::new(vec![w.clone()], 0.05, 0.75);
    // first step: lr / √(1-β) = 0.05 / 0.5 = 0.1
    step_with_grad(&mut optim, &w, &[1., -1.]);
    assert_eq!(w.0.dtype(), DType::F32);
    assert_close(&w.to_vec(), &[0.9, 1.1], 1e-6);
}

// ---- Lion ----

/// Every element moves by exactly `lr`; an element with a zero gradient
/// (and zero momentum) has `sign(0) = 0` and does not move.
#[test]
fn lion_moves_each_element_by_lr() {
    let w = param(&[1., 1., 1.]);
    let mut optim = LION::new(vec![w.clone()], 0.1, (0.9, 0.99));
    step_with_grad(&mut optim, &w, &[1000., -1e-3, 0.]);
    assert_close(&w.to_vec(), &[0.9, 1.1, 1.], 1e-12);
}

/// The step mixes the *old* momentum with β1, and the momentum is then
/// updated with β2. After `g = 1`: `m = 0.01`. A small opposite gradient
/// `g = -0.05` gives `c = 0.9·0.01 + 0.1·(-0.05) = 0.004 > 0`: the momentum
/// wins and `w` keeps going down.
#[test]
fn lion_uses_the_momentum_for_the_direction() {
    let w = param(&[0.]);
    let mut optim = LION::new(vec![w.clone()], 0.1, (0.9, 0.99));
    step_with_grad(&mut optim, &w, &[1.]);
    step_with_grad(&mut optim, &w, &[-0.05]);
    assert_close(&w.to_vec(), &[-0.2], 1e-12);
    // a larger opposite gradient wins over the momentum:
    // m = 0.99·0.01 + 0.01·(-0.05) = 0.0094; c = 0.9·0.0094 + 0.1·(-1) < 0
    step_with_grad(&mut optim, &w, &[-1.]);
    assert_close(&w.to_vec(), &[-0.1], 1e-12);
}

#[test]
fn lion_maximize_climbs_the_gradient() {
    let w = param(&[0.]);
    let mut optim = LION::new(vec![w.clone()], 0.1, (0.9, 0.99));
    optim.maximize();
    step_with_grad(&mut optim, &w, &[2.]);
    assert_close(&w.to_vec(), &[0.1], 1e-12);
}

// ---- all of them ----

#[test]
fn all_optimizers_minimize_a_quadratic() {
    let near_3 = |w: Vec<f64>, tol: f64, name: &str| {
        for x in &w {
            assert!((x - 3.).abs() < tol, "{name} ended at {w:?}");
        }
    };
    near_3(minimize_quadratic(|p| Box::new(Adam::new(p, 0.1, (0.9, 0.999))), 500), 1e-2, "Adam");
    near_3(
        minimize_quadratic(|p| Box::new(AdamW::new(p, 0.1, (0.9, 0.999), 0.)), 500),
        1e-2,
        "AdamW",
    );
    near_3(minimize_quadratic(|p| Box::new(Adagrad::new(p, 1.)), 500), 1e-2, "Adagrad");
    near_3(minimize_quadratic(|p| Box::new(RMSProp::new(p, 0.01, 0.99)), 1000), 1e-2, "RMSProp");
    // Lion's steps are always ±lr and its momentum (β2 = 0.99) is slow to
    // turn, so it overshoots and oscillates around the minimum for a while
    near_3(minimize_quadratic(|p| Box::new(LION::new(p, 0.01, (0.9, 0.99))), 2000), 0.05, "Lion");
}

/// Weight decay pulls the minimum of `sum((w - 3)²)` toward 0. Adam's
/// normalized step `m̂/√v̂` is about 1 in size, so the decay `λ·w` balances
/// it near `w = 1/λ = 2`, well below 3.
#[test]
fn adamw_decay_lowers_the_minimum() {
    let w = minimize_quadratic(|p| Box::new(AdamW::new(p, 0.05, (0.9, 0.999), 0.5)), 1000);
    assert!(w.iter().all(|x| *x > 1.5 && *x < 2.1), "{w:?}");
}

#[test]
fn skip_parameters_without_grad() {
    let used = param(&[1.]);
    let unused = param(&[5.]);
    let all = || vec![used.clone(), unused.clone()];
    let mut optims: Vec<Box<dyn Optim>> = vec![
        Box::new(Adagrad::new(all(), 0.1)),
        Box::new(RMSProp::new(all(), 0.1, 0.99)),
        Box::new(Adam::new(all(), 0.1, (0.9, 0.999))),
        Box::new(AdamW::new(all(), 0.1, (0.9, 0.999), 0.5)),
        Box::new(LION::new(all(), 0.1, (0.9, 0.99))),
    ];
    for optim in optims.iter_mut() {
        optim.zero_grad();
        used.0.clone().sum(None, false).backward();
        optim.step();
        // weight decay too only touches parameters that got a gradient
        assert_eq!(unused.to_vec(), vec![5.]);
    }
}

#[test]
fn change_lr_scales_the_step() {
    let w = param(&[0.]);
    let mut optim = LION::new(vec![w.clone()], 0.1, (0.9, 0.99));
    optim.change_lr(0.5);
    assert_eq!(optim.lr(), 0.05);
    step_with_grad(&mut optim, &w, &[1.]);
    assert_close(&w.to_vec(), &[-0.05], 1e-12);
}
