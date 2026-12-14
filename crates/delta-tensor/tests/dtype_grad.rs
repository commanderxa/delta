//! Stage B, steps 6–7: constructors with a dtype, and gradients that keep
//! the dtype of their tensor.

use delta_tensor::{
    DType, Tensor, default_dtype, ones_with, randn_with, tensor, uniform_with, zeros, zeros_like,
    zeros_with, ones_like,
};

// ---------- constructors ----------

#[test]
fn zeros_with_sets_dtype_and_values() {
    let x = zeros_with(&[2, 3], DType::BF16);
    assert_eq!(x.dtype(), DType::BF16);
    assert_eq!(x.shape(), vec![2, 3]);
    assert_eq!(x.to_vec(), vec![0.0; 6]);
}

#[test]
fn ones_with_sets_dtype_and_values() {
    let x = ones_with(&[4], DType::F16);
    assert_eq!(x.dtype(), DType::F16);
    assert_eq!(x.to_vec(), vec![1.0; 4]);
}

#[test]
fn plain_constructors_use_the_default_dtype() {
    assert_eq!(zeros(&[2]).dtype(), default_dtype());
}

#[test]
fn constructors_with_a_dtype_are_leaves() {
    // unlike zeros(..).to(dtype), which is a Cast node
    let x = zeros_with(&[2], DType::F32);
    (x.clone() * 2.0_f64).sum(None, false).backward();
    assert!(x.grad().is_some());
}

#[test]
fn zeros_like_and_ones_like_follow_the_input_dtype() {
    let x = tensor(&[1., 2., 3.], &[3]).to(DType::F32);
    let z = zeros_like(&x);
    let o = ones_like(&x);
    assert_eq!(z.dtype(), DType::F32);
    assert_eq!(o.dtype(), DType::F32);
    assert_eq!(z.shape(), vec![3]);
    assert_eq!(o.to_vec(), vec![1.0; 3]);
}

#[test]
fn randn_with_sets_dtype_and_range() {
    let x = randn_with(&[100], DType::F16);
    assert_eq!(x.dtype(), DType::F16);
    assert!(x.to_vec().iter().all(|v| (0.0..1.0).contains(v)));
}

#[test]
fn uniform_with_sets_dtype_and_range() {
    let x = uniform_with(&[100], -2.0, 3.0, DType::F32);
    assert_eq!(x.dtype(), DType::F32);
    // values are rounded to f32, so allow the bounds themselves
    assert!(x.to_vec().iter().all(|v| (-2.0..=3.0).contains(v)));
}

#[test]
fn from_vec_typed_takes_the_dtype_from_the_element_type() {
    let x = Tensor::from_vec_typed(vec![1f32, 2.], &[2]);
    assert_eq!(x.dtype(), DType::F32);
    assert_eq!(x.to_vec(), vec![1., 2.]);

    let h = Tensor::from_vec_typed(vec![half::f16::from_f64(0.5)], &[1]);
    assert_eq!(h.dtype(), DType::F16);
    assert_eq!(h.to_vec(), vec![0.5]);
}

#[test]
#[should_panic]
fn from_vec_typed_panics_on_wrong_length() {
    Tensor::from_vec_typed(vec![1f32, 2., 3.], &[2, 2]);
}

// ---------- gradient dtype ----------

#[test]
fn grad_of_a_leaf_has_its_dtype() {
    let x = ones_with(&[3], DType::F32);
    (x.clone() * 2.0_f64).sum(None, false).backward();
    let g = x.grad().unwrap();
    assert_eq!(g.dtype(), DType::F32);
    assert_eq!(g.to_vec(), vec![2., 2., 2.]);
}

#[test]
fn grad_through_a_cast_has_the_parent_dtype() {
    let x = tensor(&[1., 2.], &[2]); // default dtype
    x.to(DType::F16).sum(None, false).backward();
    assert_eq!(x.grad().unwrap().dtype(), default_dtype());

    let y = ones_with(&[2], DType::F32);
    y.to(DType::F64).sum(None, false).backward();
    assert_eq!(y.grad().unwrap().dtype(), DType::F32);
}

#[test]
fn grad_accumulates_in_its_dtype() {
    let x = ones_with(&[2], DType::F32);
    x.clone().sum(None, false).backward();
    x.clone().sum(None, false).backward();
    let g = x.grad().unwrap();
    assert_eq!(g.dtype(), DType::F32);
    assert_eq!(g.to_vec(), vec![2., 2.]);
}

#[test]
fn zero_grad_keeps_the_dtype() {
    let x = ones_with(&[2], DType::BF16);
    x.clone().sum(None, false).backward();
    x.zero_grad(false);
    let g = x.grad().unwrap();
    assert_eq!(g.dtype(), DType::BF16);
    assert_eq!(g.to_vec(), vec![0., 0.]);
}

#[test]
fn f16_grad_is_rounded_to_f16() {
    let x = ones_with(&[1], DType::F16);
    (x.clone() * (1.0_f64 / 3.0)).sum(None, false).backward();
    let g = x.grad().unwrap().to_vec()[0];
    assert_eq!(g, half::f16::from_f64(1.0 / 3.0).to_f64());
    assert_ne!(g, 1.0 / 3.0);
}

#[test]
fn grad_of_a_view_has_the_base_dtype() {
    let x = ones_with(&[2, 3], DType::F32);
    x.transpose(0, 1).sum(None, false).backward();
    assert_eq!(x.grad().unwrap().dtype(), DType::F32);
    assert_eq!(x.grad().unwrap().to_vec(), vec![1.0; 6]);
}
