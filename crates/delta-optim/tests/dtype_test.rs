use delta_nn as nn;
use delta_optim::{Optim, SGD};
use delta_tensor::{DType, ones_with};

#[test]
fn sgd_step_keeps_the_parameter_dtype() {
    let w = nn::Parameter(ones_with(&[2], DType::F32));
    let mut optim = SGD::new(vec![w.clone()], 0.5);
    w.0.clone().sum(None, false).backward();
    optim.step();
    assert_eq!(w.0.dtype(), DType::F32);
    assert_eq!(w.to_vec(), vec![0.5, 0.5]);
}

#[test]
fn sgd_step_rounds_into_a_narrow_dtype() {
    // 1 - 1e-4 is not representable in bf16 (steps of 1/256 just below 1)
    let w = nn::Parameter(ones_with(&[1], DType::BF16));
    let mut optim = SGD::new(vec![w.clone()], 1e-4);
    w.0.clone().sum(None, false).backward();
    optim.step();
    assert_eq!(w.0.dtype(), DType::BF16);
    assert_eq!(w.to_vec(), vec![1.0]);
}
