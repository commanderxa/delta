//! The autograd machinery: `with_grad_fn`, `no_grad` and `grad_fn` names.
//! Also checks that a graph is freed once its output is dropped.

use delta_tensor::{DType, Tensor, is_grad_enabled, no_grad, tensor};

fn grad_fn_name(t: &Tensor) -> Option<String> {
    t.to_string()
        .split("grad_fn=<")
        .nth(1)
        .map(|s| s.split('>').next().unwrap().to_string())
}

#[test]
fn op_result_records_its_grad_fn() {
    let a = tensor(&[1., 2.], &[2]);
    let b = tensor(&[3., 4.], &[2]);
    assert_eq!(grad_fn_name(&(a.clone() * b.clone())).as_deref(), Some("MulBackward"));
    assert_eq!(grad_fn_name(&(a.clone() + b.clone())).as_deref(), Some("AddBackward"));
    assert_eq!(grad_fn_name(&a.sum(None, false)).as_deref(), Some("SumBackward"));
    assert_eq!(grad_fn_name(&a.max(None, false)).as_deref(), Some("MaxBackward"));
    assert_eq!(grad_fn_name(&a.exp()).as_deref(), Some("ExpBackward"));
    assert_eq!(grad_fn_name(&a.to(DType::F32)).as_deref(), Some("CastBackward"));
    assert_eq!(grad_fn_name(&a.reshape(&[1, 2])).as_deref(), Some("ViewBackward"));
    assert_eq!(grad_fn_name(&a.sin()).as_deref(), Some("SinBackward"));
    assert_eq!(grad_fn_name(&a.cos()).as_deref(), Some("CosBackward"));
    assert_eq!(grad_fn_name(&a.tan()).as_deref(), Some("TanBackward"));
    assert_eq!(grad_fn_name(&a.sign()).as_deref(), Some("SignBackward"));
}

#[test]
fn no_input_requires_grad_gives_a_plain_tensor() {
    let a = tensor(&[1., 2.], &[2]).requires_grad(false);
    let b = tensor(&[3., 4.], &[2]).requires_grad(false);
    let c = a * b;
    assert!(!c.is_requires_grad());
    assert_eq!(grad_fn_name(&c), None);
}

#[test]
fn no_grad_records_nothing_and_restores_the_mode() {
    let a = tensor(&[1., 2.], &[2]);
    assert!(is_grad_enabled());
    let c = no_grad(|| {
        assert!(!is_grad_enabled());
        (a.clone() * 3.0_f64).exp().sum(None, false)
    });
    assert!(is_grad_enabled());
    assert!(!c.is_requires_grad());
    assert_eq!(grad_fn_name(&c), None);
    // the input is untouched and still a leaf that requires grad
    assert!(a.is_requires_grad());
}

#[test]
fn no_grad_restores_the_mode_after_a_panic() {
    let r = std::panic::catch_unwind(|| no_grad(|| panic!("inside no_grad")));
    assert!(r.is_err());
    assert!(is_grad_enabled());
}

#[test]
fn nested_no_grad() {
    no_grad(|| {
        no_grad(|| assert!(!is_grad_enabled()));
        assert!(!is_grad_enabled());
    });
    assert!(is_grad_enabled());
}

#[test]
fn gradients_have_no_graph() {
    let a = tensor(&[1., 2.], &[2]);
    (a.clone() * a.clone()).sum(None, false).backward();
    let g = a.grad().unwrap();
    assert_eq!(g.to_vec(), vec![2., 4.]);
    assert!(!g.is_requires_grad());
    assert_eq!(grad_fn_name(&g), None);
}

#[test]
fn transpose_of_1d_is_a_new_node() {
    // a no-op transpose must not turn its input into its own child
    let a = tensor(&[1., 2., 3.], &[3]);
    let t = a.t();
    assert_eq!(grad_fn_name(&a), None);
    t.sum(None, false).backward();
    assert_eq!(a.grad().unwrap().to_vec(), vec![1., 1., 1.]);
}

#[test]
fn free_functions_record_the_graph() {
    // the free functions must not call kernels directly (no graph)
    let a = tensor(&[0.5, 1.], &[2]);
    for (name, y) in [
        ("SinBackward", delta_tensor::sin(&a)),
        ("CosBackward", delta_tensor::cos(&a)),
        ("TanBackward", delta_tensor::tan(&a)),
        ("SignBackward", delta_tensor::sign(&a)),
        ("MulBackward", delta_tensor::deg2rad(&a)),
    ] {
        assert_eq!(grad_fn_name(&y).as_deref(), Some(name));
    }
    delta_tensor::sin(&a).sum(None, false).backward();
    assert_eq!(a.grad().unwrap().to_vec(), vec![0.5f64.cos(), 1f64.cos()]);
}

#[test]
fn sign_gradient_is_zero() {
    let a = tensor(&[-2., 3.], &[2]);
    (a.sign() * 5.0_f64).sum(None, false).backward();
    assert_eq!(a.grad().unwrap().to_vec(), vec![0., 0.]);
}

#[test]
fn detach_shares_storage_and_has_no_graph() {
    let a = tensor(&[1., 2., 3.], &[3]);
    let y = a.exp();
    let d = y.detach();
    assert!(!d.is_requires_grad());
    assert_eq!(grad_fn_name(&d), None);
    assert_eq!(d.to_vec(), y.to_vec());
    // same storage: a write through one is seen by the other
    d.set_data(vec![7., 8., 9.]);
    assert_eq!(y.to_vec(), vec![7., 8., 9.]);
    // the original keeps its graph
    assert_eq!(grad_fn_name(&y).as_deref(), Some("ExpBackward"));
}

#[test]
fn detach_keeps_a_view_layout() {
    let a = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let t = a.t();
    let d = t.detach();
    assert_eq!(d.shape(), vec![3, 2]);
    assert_eq!(d.to_vec(), t.to_vec());
}

#[test]
fn detached_input_gets_no_gradient() {
    let a = tensor(&[1., 2.], &[2]);
    let y = (a.detach() * a.clone()).sum(None, false);
    y.backward();
    // only the attached factor contributes: d(c * a)/da = c
    assert_eq!(a.grad().unwrap().to_vec(), vec![1., 2.]);
}

// ---- memory: the graph is freed ----
//
// A `GradFn` that saved its op's own output would be an `Rc` cycle (the
// output owns the `GradFn`, which owns the output), so the graph would never
// be freed. A leaked node keeps its inputs alive through `prev`, so once the
// output is dropped every leaf must be the only owner of itself again.

#[test]
fn graph_is_freed_when_the_output_is_dropped() {
    let a = tensor(&[1., 2.], &[2]).requires_grad(true);
    let y = (a.exp() * a.clone()).log().sum(None, false);
    assert!(a.ref_count() > 1, "the graph should hold `a`");
    y.backward();
    drop(y);
    assert_eq!(a.ref_count(), 1, "the graph leaked");
}

/// `exp` saves its output (detached) for the backward pass; that must not
/// be a cycle.
#[test]
fn saving_a_detached_output_does_not_leak() {
    let a = tensor(&[1., 2.], &[2]).requires_grad(true);
    let y = a.exp();
    assert!(a.ref_count() > 1, "the graph should hold `a`");
    drop(y);
    assert_eq!(a.ref_count(), 1, "exp's output node leaked");
}
