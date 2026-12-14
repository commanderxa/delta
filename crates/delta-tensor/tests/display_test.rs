//! Printing tensors in PyTorch's style.

use delta_tensor::{DType, Tensor, arange, tensor, zeros};

/// A tensor that does not require a gradient, so no suffix is printed.
fn plain(data: &[f64], shape: &[usize]) -> Tensor {
    tensor(data, shape).requires_grad(false)
}

fn show(t: &Tensor) -> String {
    format!("{t}")
}

// ---------- values ----------

#[test]
fn whole_floats_print_with_a_trailing_dot() {
    assert_eq!(show(&plain(&[1., 2., 3.], &[3])), "tensor([1., 2., 3.])");
}

#[test]
fn fractions_print_with_four_decimals_right_aligned() {
    assert_eq!(
        show(&plain(&[0.1, 2.5, -3.], &[3])),
        "tensor([ 0.1000,  2.5000, -3.0000])"
    );
}

#[test]
fn wide_ranges_print_in_scientific_notation() {
    assert_eq!(
        show(&plain(&[1e-5, 1.0, 12345.0], &[3])),
        "tensor([1.0000e-05, 1.0000e+00, 1.2345e+04])"
    );
}

#[test]
fn nan_and_infinity() {
    assert_eq!(
        show(&plain(&[f64::NAN, f64::INFINITY, -1.5], &[3])),
        "tensor([    nan,     inf, -1.5000])"
    );
}

#[test]
fn integers_and_bools() {
    let i = plain(&[1., -2., 300.], &[3]).to(DType::I64);
    assert_eq!(show(&i), "tensor([  1,  -2, 300])");
    let b = plain(&[1., 0.], &[2]).to(DType::Bool);
    assert_eq!(show(&b), "tensor([ True, False])");
}

// ---------- shapes ----------

#[test]
fn scalar() {
    assert_eq!(show(&plain(&[3.], &[])), "tensor(3.)");
}

#[test]
fn matrix_rows_align_under_the_first_bracket() {
    assert_eq!(
        show(&plain(&[1., 2., 3., 4.], &[2, 2])),
        "tensor([[1., 2.],\n        [3., 4.]])"
    );
}

#[test]
fn blocks_of_3d_tensors_are_separated_by_a_blank_line() {
    let t = plain(&[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 2, 2]);
    assert_eq!(
        show(&t),
        "tensor([[[1., 2.],\n         [3., 4.]],\n\n        [[5., 6.],\n         [7., 8.]]])"
    );
}

#[test]
fn empty_tensors() {
    assert_eq!(show(&plain(&[], &[0])), "tensor([])");
    assert_eq!(
        show(&zeros(&[0, 3]).requires_grad(false)),
        "tensor([], size=(0, 3))"
    );
}

#[test]
fn long_rows_wrap_at_80_columns() {
    let s = show(&arange(0., 40., 1.).requires_grad(false));
    assert!(s.lines().count() > 1);
    assert!(s.lines().all(|l| l.len() <= 80), "{s}");
    assert!(s.lines().skip(1).all(|l| l.starts_with("        ")));
}

#[test]
fn large_tensors_are_summarized() {
    let s = show(&arange(0., 2000., 1.).requires_grad(false));
    assert!(s.contains("..."));
    assert!(s.starts_with("tensor([0.0000e+00, 1.0000e+00, 2.0000e+00, ...,"));
    assert!(s.ends_with("1.9990e+03])"));

    let m = show(&arange(0., 2000., 1.).requires_grad(false).reshape(&[40, 50]));
    // 3 rows, a `...` row, 3 rows
    assert_eq!(m.matches("        ...,").count(), 1);
}

#[test]
fn a_view_is_printed_in_logical_order() {
    let t = plain(&[1., 2., 3., 4., 5., 6.], &[2, 3]).transpose(0, 1);
    assert_eq!(
        show(&t),
        "tensor([[1., 4.],\n        [2., 5.],\n        [3., 6.]])"
    );
}

// ---------- suffixes ----------

#[test]
fn dtype_is_shown_unless_default_float_int64_or_bool() {
    let x = plain(&[1., 2.], &[2]);
    assert_eq!(show(&x.to(DType::F32)), "tensor([1., 2.], dtype=delta.float32)");
    assert_eq!(show(&x.to(DType::I32)), "tensor([1, 2], dtype=delta.int32)");
    assert_eq!(show(&x.to(DType::I64)), "tensor([1, 2])");
    assert_eq!(show(&x), "tensor([1., 2.])");
}

#[test]
fn leaves_show_requires_grad_and_results_show_grad_fn() {
    let x = tensor(&[1., 2.], &[2]);
    assert_eq!(show(&x), "tensor([1., 2.], requires_grad=True)");
    assert_eq!(show(&(x.clone() + x.clone())), "tensor([2., 4.], grad_fn=<AddBackward>)");
    let c = x.to(DType::F16);
    assert_eq!(show(&c), "tensor([1., 2.], dtype=delta.float16, grad_fn=<CastBackward>)");
}

#[test]
fn views_without_grad_show_no_grad_fn() {
    let t = arange(0., 6., 1.).requires_grad(false).reshape(&[2, 3]);
    assert_eq!(show(&t), "tensor([[0., 1., 2.],\n        [3., 4., 5.]])");
}

#[test]
fn gradients_print_without_suffix() {
    let x = tensor(&[1., 2.], &[2]);
    (x.clone() * 3.0_f64).sum(None, false).backward();
    assert_eq!(show(&x.grad().unwrap()), "tensor([3., 3.])");
}
