//! The autograd machinery: `with_grad_fn`, `no_grad` and `grad_fn` names.
//! (That a graph is freed is tested inside the crate, in `functions.rs`.)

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
