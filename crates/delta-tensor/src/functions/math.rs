use crate::{Tensor, functions::GradFn, kernels};

//    ---    //
//    LOG    //
//    ---    //

/// d(log_b x)/dx = 1 / (x * ln b)
struct LogBackward {
    x: Tensor,
    base: f64,
}
impl GradFn for LogBackward {
    fn name(&self) -> &'static str {
        "Log"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let ln_b = self.base.ln();
        vec![Some(g.clone() / (self.x.clone() * ln_b))]
    }
}

/// `log_base(x)` for every element; `f` computes it (`f64::ln`, `log2`, ...).
pub fn log(a: &Tensor, base: f64, f: fn(f64) -> f64) -> Tensor {
    let out = kernels::math::log(a, f);
    out.with_grad_fn(vec![a.clone()], || LogBackward { x: a.clone(), base })
}

//    ---    //
//    EXP    //
//    ---    //

/// d(e^x)/dx = e^x, which is the output: it is saved instead of being
/// recomputed. Saved detached (shares the storage, no graph): the output
/// itself owns this `GradFn`, so saving it would be an `Rc` cycle.
struct ExpBackward {
    out: Tensor,
}
impl GradFn for ExpBackward {
    fn name(&self) -> &'static str {
        "Exp"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.clone() * self.out.clone())]
    }
}

pub fn exp(a: &Tensor) -> Tensor {
    let out = kernels::math::exp(a);
    let saved = out.detach(); // no copy of the data
    out.with_grad_fn(vec![a.clone()], || ExpBackward { out: saved })
}

//    ---    //
//    POW    //
//    ---    //

/// d(x^n)/dx = n * x^(n-1)
struct PowBackward {
    x: Tensor,
    n: f64,
}
impl GradFn for PowBackward {
    fn name(&self) -> &'static str {
        "Pow"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(g.clone() * self.n * self.x.clone().pow(self.n - 1.))]
    }
}

pub fn pow(a: &Tensor, n: f64) -> Tensor {
    let out = kernels::math::pow(a, n);
    out.with_grad_fn(vec![a.clone()], || PowBackward { x: a.clone(), n })
}
