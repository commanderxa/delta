use delta_tensor::{DType};

#[test]
fn promote() {
    assert_eq!(delta_tensor::promote(DType::F32, DType::F64).unwrap(), DType::F64);
    assert_eq!(delta_tensor::promote(DType::F32, DType::F32).unwrap(), DType::F32);
}