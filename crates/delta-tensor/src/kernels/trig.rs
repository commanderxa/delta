use crate::{Tensor, tensor::impl_::TensorImpl};

pub fn sin(tensor: &Tensor) -> Tensor {
    let mut data = tensor.to_vec();
    for item in data.iter_mut() {
        *item = item.sin();
    }
    let inner = TensorImpl::from_vec(data, &tensor.shape());
    Tensor::new(inner)
}

pub fn cos(tensor: &Tensor) -> Tensor {
    let mut data = tensor.to_vec();
    for item in data.iter_mut() {
        *item = item.cos();
    }
    let inner = TensorImpl::from_vec(data, &tensor.shape());
    Tensor::new(inner)
}

pub fn tan(tensor: &Tensor) -> Tensor {
    let mut data = tensor.to_vec();
    for item in data.iter_mut() {
        *item = item.tan();
    }
    let inner = TensorImpl::from_vec(data, &tensor.shape());
    Tensor::new(inner)
}

pub fn sign(tensor: &Tensor) -> Tensor {
    let mut data = tensor.to_vec();
    for item in data.iter_mut() {
        *item = item.signum();
    }
    let inner = TensorImpl::from_vec(data, &tensor.shape());
    Tensor::new(inner)
}
