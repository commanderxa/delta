//! Trigonometric functions (in radians) and `sign`.

use crate::{GradFn, Tensor, kernels};

//    ---    //
//    SIN    //
//    ---    //

/// d(sin x)/dx = cos x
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

//    ---    //
//    COS    //
//    ---    //

/// d(cos x)/dx = -sin x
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

//    ---    //
//    TAN    //
//    ---    //

/// d(tan x)/dx = (cos²x + sin²x) / cos²x = 1 / cos²x
struct TanBackward {
    x: Tensor,
}
impl GradFn for TanBackward {
    fn name(&self) -> &'static str {
        "Tan"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let cos = kernels::trig::cos(&self.x);
        vec![Some(g.clone() / cos.pow(2.))]
    }
}

pub fn tan(a: &Tensor) -> Tensor {
    let out = kernels::trig::tan(a);
    out.with_grad_fn(vec![a.clone()], || TanBackward { x: a.clone() })
}

//    ----    //
//    SIGN    //
//    ----    //

/// `sign` is flat everywhere except at 0, where it jumps: its gradient is
/// zero (PyTorch does the same). Only the shape is needed.
struct SignBackward {
    shape: Vec<usize>,
}
impl GradFn for SignBackward {
    fn name(&self) -> &'static str {
        "Sign"
    }
    fn backward(&self, _g: &Tensor) -> Vec<Option<Tensor>> {
        // zeros, not `g * 0`: that would turn an infinite or NaN `g` into NaN
        let n = self.shape.iter().product();
        vec![Some(Tensor::from_vec(vec![0.0; n], &self.shape))]
    }
}

pub fn sign(a: &Tensor) -> Tensor {
    let out = kernels::trig::sign(a);
    out.with_grad_fn(vec![a.clone()], || SignBackward { shape: a.shape() })
}

//    -----------    //
//    CONVERSIONS    //
//    -----------    //

// Composite: built from `*` and `/`, so they need no `GradFn` of their own.

/// Degrees to radians: `x * pi / 180`.
pub fn deg2rad(deg: &Tensor) -> Tensor {
    deg.clone() * (std::f64::consts::PI / 180.)
}

/// Radians to degrees: `x * 180 / pi`.
pub fn rad2deg(rad: &Tensor) -> Tensor {
    rad.clone() * (180. / std::f64::consts::PI)
}
