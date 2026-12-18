use crate::{GradFn, Tensor, kernels};

struct SinBackward {
    x: Tensor,
}
impl GradFn for SinBackward {
    fn name(&self) -> &'static str {
        "Sin"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.clone() * kernels::trig::cos(&self.x))]
    }
}

pub fn sin(a: &Tensor) -> Tensor {
    let out = kernels::trig::sin(a);
    out.with_grad_fn(vec![a.clone()], || SinBackward { x: a.clone() })
}

struct CosBackward {
    x: Tensor,
}
impl GradFn for CosBackward {
    fn name(&self) -> &'static str {
        "Cos"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.clone() * -kernels::trig::sin(&self.x))]
    }
}

pub fn cos(a: &Tensor) -> Tensor {
    let out = kernels::trig::cos(a);
    out.with_grad_fn(vec![a.clone()], || CosBackward { x: a.clone() })
}

struct TanBackward {
    x: Tensor,
}
impl GradFn for TanBackward {
    fn name(&self) -> &'static str {
        "Tan"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let _sin = kernels::trig::sin(&self.x.clone());
        let _cos = kernels::trig::cos(&self.x.clone());
        vec![Some(
            g.clone() * (_cos.clone() * _cos.clone() + _sin.clone() * _sin) / (_cos.pow(2)),
        )]
    }
}

pub fn tan(a: &Tensor) -> Tensor {
    let out = kernels::trig::tan(a);
    out.with_grad_fn(vec![a.clone()], || TanBackward { x: a.clone() })
}

struct SignBackward {
    sign: Tensor,
}
impl GradFn for SignBackward {
    fn name(&self) -> &'static str {
        "Sign"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(self.sign.clone() * g.clone())]
    }
}

pub fn sign(a: &Tensor) -> Tensor {
    let out = kernels::trig::sign(a);
    let sign = Tensor::from_vec(out.to_vec(), &out.shape());
    out.with_grad_fn(vec![a.clone()], || SignBackward { sign })
}

pub fn deg2rad(deg: Tensor) -> Tensor {
    deg * std::f64::consts::PI / 180.
}

pub fn rad2deg(rad: Tensor) -> Tensor {
    rad / std::f64::consts::PI * 180.
}
