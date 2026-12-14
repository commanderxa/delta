use delta_tensor::{DType, Tensor, default_dtype, promote, tensor};
use float8::F8E4M3;
use half::{bf16, f16};

// ---------- DType / promote ----------

#[test]
fn promote_picks_the_wider_float() {
    assert_eq!(promote(DType::F32, DType::F64).unwrap(), DType::F64);
    assert_eq!(promote(DType::F32, DType::F32).unwrap(), DType::F32);
}

#[test]
fn promote_f16_bf16_goes_to_f32() {
    assert_eq!(promote(DType::F16, DType::BF16).unwrap(), DType::F32);
    assert_eq!(promote(DType::BF16, DType::F16).unwrap(), DType::F32);
}

#[test]
fn promote_is_symmetric_and_never_narrows() {
    let all = [DType::F16, DType::BF16, DType::F32, DType::F64];
    for a in all {
        for b in all {
            let ab = promote(a, b).unwrap();
            assert_eq!(ab, promote(b, a).unwrap(), "{a:?} vs {b:?}");
            assert!(ab.size() >= a.size() && ab.size() >= b.size(), "{a:?} + {b:?} -> {ab:?}");
        }
    }
}

#[test]
fn dtype_size_in_bytes_and_name() {
    assert_eq!(DType::F8E4M3.size(), 1);
    assert_eq!(DType::F16.size(), 2);
    assert_eq!(DType::BF16.size(), 2);
    assert_eq!(DType::F32.size(), 4);
    assert_eq!(DType::F64.size(), 8);
    assert_eq!(DType::F32.name(), "float32");
    assert_eq!(DType::BF16.name(), "bfloat16");
}

// ---------- Tensor::dtype ----------

#[test]
fn new_tensors_use_the_default_dtype() {
    assert_eq!(tensor(&[1., 2.], &[2]).dtype(), default_dtype());
}

#[test]
fn op_results_use_the_default_dtype() {
    let x = tensor(&[1., 2.], &[2]);
    assert_eq!((x.clone() + x).dtype(), default_dtype());
}

// ---------- Tensor::to: values ----------

#[test]
fn to_changes_the_dtype() {
    let x = tensor(&[1., 2., 3.], &[3]);
    for d in [DType::F8E4M3, DType::F16, DType::BF16, DType::F32, DType::F64] {
        assert_eq!(x.to(d).dtype(), d);
    }
}

#[test]
fn to_keeps_the_shape() {
    let x = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    assert_eq!(x.to(DType::F32).shape(), vec![2, 3]);
}

#[test]
fn to_f32_really_stores_f32() {
    // 0.1 has no exact binary form: f32 keeps fewer bits than f64
    let y = tensor(&[0.1], &[1]).to(DType::F32).to_vec()[0];
    assert_ne!(y, 0.1);
    assert!((y - 0.1).abs() < 1e-8, "{y}");
    assert_eq!(y, 0.1f32 as f64);
}

#[test]
fn to_f16_rounds() {
    // f16 has a 10-bit mantissa: steps of ~0.001 near 1
    assert_eq!(tensor(&[1.0001], &[1]).to(DType::F16).to_vec(), vec![1.0]);
}

#[test]
fn to_bf16_rounds() {
    // bf16 has a 7-bit mantissa: steps of 1/128 near 1
    assert_eq!(tensor(&[1.001], &[1]).to(DType::BF16).to_vec(), vec![1.0]);
}

#[test]
fn round_trip_through_a_wider_dtype_is_exact() {
    let data = [0.5, -2.25, 1024.0];
    let x = tensor(&data, &[3]).to(DType::F32);
    assert_eq!(x.to(DType::F64).to(DType::F32).to_vec(), data.to_vec());
}

#[test]
fn to_a_view_casts_its_logical_order() {
    let x = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let t = x.transpose(0, 1); // [[1, 4], [2, 5], [3, 6]]
    let c = t.to(DType::F32);
    assert_eq!(c.shape(), vec![3, 2]);
    assert_eq!(c.to_vec(), vec![1., 4., 2., 5., 3., 6.]);
}

// ---------- Tensor::to: autograd ----------

#[test]
fn to_same_dtype_returns_the_same_node() {
    // no new node: the gradient lands on x itself
    let x = tensor(&[1., 2.], &[2]);
    let y = x.to(x.dtype());
    (y * 3.0_f64).sum(None, false).backward();
    assert_eq!(x.grad().unwrap().to_vec(), vec![3., 3.]);
}

#[test]
fn cast_of_a_leaf_requires_grad() {
    let x = tensor(&[1., 2.], &[2]);
    assert!(x.to(DType::F32).is_requires_grad());
}

#[test]
fn cast_without_grad_records_no_graph() {
    let x = tensor(&[1., 2.], &[2]).requires_grad(false);
    assert!(!x.to(DType::F32).is_requires_grad());
}

#[test]
fn grad_flows_through_a_cast_of_a_leaf() {
    let x = tensor(&[1., 2., 3.], &[3]);
    x.to(DType::F32).sum(None, false).backward();
    assert_eq!(x.grad().unwrap().to_vec(), vec![1., 1., 1.]);
}

#[test]
fn grad_flows_through_a_cast_of_an_op_result() {
    // d(sum(a*b))/da = b: the cast must sit after Mul, not replace it
    let a = tensor(&[1., 2.], &[2]);
    let b = tensor(&[3., 4.], &[2]);
    (a.clone() * b.clone()).to(DType::F32).sum(None, false).backward();
    assert_eq!(a.grad().unwrap().to_vec(), vec![3., 4.]);
    assert_eq!(b.grad().unwrap().to_vec(), vec![1., 2.]);
}

#[test]
fn grad_flows_through_two_casts() {
    let x = tensor(&[1., 2.], &[2]);
    (x.to(DType::F32).to(DType::F16) * 2.0_f64).sum(None, false).backward();
    assert_eq!(x.grad().unwrap().to_vec(), vec![2., 2.]);
}

#[test]
fn grad_flows_through_a_cast_of_a_view() {
    let x = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let w = tensor(&[1., 2., 3., 4., 5., 6.], &[3, 2]).requires_grad(false);
    (x.transpose(0, 1).to(DType::F32) * w).sum(None, false).backward();
    // grad of x is w transposed back: [[1, 3, 5], [2, 4, 6]]
    assert_eq!(x.grad().unwrap().to_vec(), vec![1., 3., 5., 2., 4., 6.]);
}

// ---------- integer and bool dtypes ----------

#[test]
fn int_and_bool_sizes_and_names() {
    assert_eq!(DType::Bool.size(), 1);
    assert_eq!(DType::I8.size(), 1);
    assert_eq!(DType::I16.size(), 2);
    assert_eq!(DType::I32.size(), 4);
    assert_eq!(DType::I64.size(), 8);
    assert_eq!(DType::I64.name(), "int64");
    assert_eq!(DType::Bool.name(), "bool");
    assert!(!DType::I32.is_float() && !DType::Bool.is_float());
}

#[test]
fn to_int_truncates_toward_zero() {
    let x = tensor(&[1.7, -1.7, 2.5], &[3]).to(DType::I32);
    assert_eq!(x.dtype(), DType::I32);
    assert_eq!(x.to_vec(), vec![1., -1., 2.]);
}

#[test]
fn to_int_saturates_and_maps_nan_to_zero() {
    let x = tensor(&[1000.0, -1000.0, f64::NAN], &[3]).to(DType::I8);
    assert_eq!(x.to_vec(), vec![127., -128., 0.]);
}

#[test]
fn to_bool_is_nonzero() {
    let x = tensor(&[0.0, 2.0, -0.5, f64::NAN], &[4]).to(DType::Bool);
    assert_eq!(x.dtype(), DType::Bool);
    assert_eq!(x.to_vec(), vec![0., 1., 1., 1.]);
}

#[test]
fn bool_and_int_constructors() {
    assert_eq!(delta_tensor::ones_with(&[2], DType::Bool).to_vec(), vec![1., 1.]);
    assert_eq!(delta_tensor::arange_with(0., 3., 1., DType::I64).to_vec(), vec![0., 1., 2.]);
}

#[test]
fn promote_with_ints_and_bool() {
    assert_eq!(promote(DType::Bool, DType::I8).unwrap(), DType::I8);
    assert_eq!(promote(DType::I32, DType::I64).unwrap(), DType::I64);
    // a float wins over any integer, keeping its own size (PyTorch's rule)
    assert_eq!(promote(DType::I64, DType::F16).unwrap(), DType::F16);
}

// ---------- Tensor::from_vec_typed: one case per Element type ----------
//
// Each case compiles only if `$t: Element`, so a missing `impl_element!`
// line fails the build of this file.

macro_rules! typed_case {
    ($name:ident, $t:ty, $dtype:ident, [$a:expr, $b:expr], $want:expr) => {
        #[test]
        fn $name() {
            let data: Vec<$t> = vec![$a, $b];
            let x = Tensor::from_vec_typed(data, &[2]);
            assert_eq!(x.dtype(), DType::$dtype);
            assert_eq!(x.to_vec(), $want);
        }
    };
}

typed_case!(typed_bool, bool, Bool, [true, false], vec![1., 0.]);
typed_case!(typed_i8, i8, I8, [1, -2], vec![1., -2.]);
typed_case!(typed_i16, i16, I16, [1, -2], vec![1., -2.]);
typed_case!(typed_i32, i32, I32, [1, -2], vec![1., -2.]);
typed_case!(typed_i64, i64, I64, [1, -2], vec![1., -2.]);
typed_case!(
    typed_f8e4m3,
    F8E4M3,
    F8E4M3,
    [F8E4M3::from_f64(1.0), F8E4M3::from_f64(-0.5)],
    vec![1., -0.5]
);
typed_case!(typed_f16, f16, F16, [f16::from_f64(1.0), f16::from_f64(-0.5)], vec![1., -0.5]);
typed_case!(typed_bf16, bf16, BF16, [bf16::from_f64(1.0), bf16::from_f64(-0.5)], vec![1., -0.5]);
typed_case!(typed_f32, f32, F32, [1.0, -0.5], vec![1., -0.5]);
typed_case!(typed_f64, f64, F64, [1.0, -0.5], vec![1., -0.5]);

#[test]
#[should_panic]
fn from_vec_typed_panics_on_a_shape_mismatch() {
    Tensor::from_vec_typed(vec![1i64, 2, 3], &[2]);
}
