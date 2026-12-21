use crate::{Tensor, tensor::impl_::TensorImpl};

pub fn log(tensor: &Tensor, f: fn(f64) -> f64) -> Tensor {
    let data = tensor.to_vec().into_iter().map(f).collect();
    let inner = TensorImpl::new(data, &tensor.shape());
    Tensor::new(inner)
}

pub fn exp(tensor: &Tensor) -> Tensor {
    let mut data = tensor.to_vec();
    for item in data.iter_mut() {
        *item = item.exp(); // more accurate than E.powf(x)
    }
    let inner = TensorImpl::from_vec(data, &tensor.shape());
    Tensor::new(inner)
}

pub fn pow(tensor: &Tensor, n: f64) -> Tensor {
    let data = tensor
        .to_vec()
        .iter()
        .map(|a| a.powf(n))
        .collect::<Vec<f64>>();
    let shape = tensor.shape();
    let inner = TensorImpl::from_vec(data, &shape);
    Tensor::new(inner)
}
