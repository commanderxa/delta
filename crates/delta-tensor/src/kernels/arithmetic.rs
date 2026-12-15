use crate::{
    Tensor,
    tensor::{broadcast_shape, impl_::TensorImpl},
};

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    let out = broadcast_shape(&a.shape(), &b.shape());
    let a_vals = a.expand(&out).to_vec();
    let b_vals = b.expand(&out).to_vec();
    let data = a_vals.iter().zip(&b_vals).map(|(&x, &y)| x + y).collect();
    Tensor::new(TensorImpl::new(data, &out))
}

pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    let out = broadcast_shape(&a.shape(), &b.shape());
    let a_vals = a.expand(&out).to_vec();
    let b_vals = b.expand(&out).to_vec();
    let data = a_vals.iter().zip(&b_vals).map(|(&x, &y)| x - y).collect();
    Tensor::new(TensorImpl::new(data, &out))
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    let out = broadcast_shape(&a.shape(), &b.shape());
    let a_vals = a.expand(&out).to_vec();
    let b_vals = b.expand(&out).to_vec();
    let data = a_vals.iter().zip(&b_vals).map(|(&x, &y)| x * y).collect();
    Tensor::new(TensorImpl::new(data, &out))
}

pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    let out = broadcast_shape(&a.shape(), &b.shape());
    let a_vals = a.expand(&out).to_vec();
    let b_vals = b.expand(&out).to_vec();
    let data = a_vals.iter().zip(&b_vals).map(|(&x, &y)| x / y).collect();
    Tensor::new(TensorImpl::new(data, &out))
}
