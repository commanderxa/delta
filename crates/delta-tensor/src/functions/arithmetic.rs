//! Broadcasting `+ - * /`. Each backward computes the gradient at the
//! output's shape, then `sum_to_shape` undoes the broadcasting.

use crate::{
    Tensor,
    functions::{GradFn, sum_to_shape},
    kernels,
};

//    --------    //
//    ADDITION    //
//    --------    //

/// d(a + b)/da = 1, d(a + b)/db = 1
struct AddBackward {
    a_shape: Vec<usize>,
    b_shape: Vec<usize>,
}
impl GradFn for AddBackward {
    fn name(&self) -> &'static str {
        "Add"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![
            Some(sum_to_shape(g.clone(), &self.a_shape)),
            Some(sum_to_shape(g.clone(), &self.b_shape)),
        ]
    }
}

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    let out = kernels::arithmetic::add(a, b);
    out.with_grad_fn(vec![a.clone(), b.clone()], || AddBackward {
        a_shape: a.shape(),
        b_shape: b.shape(),
    })
}

//    -----------    //
//    SUBTRACTION    //
//    -----------    //

/// d(a - b)/da = 1, d(a - b)/db = -1
struct SubBackward {
    a_shape: Vec<usize>,
    b_shape: Vec<usize>,
}
impl GradFn for SubBackward {
    fn name(&self) -> &'static str {
        "Sub"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![
            Some(sum_to_shape(g.clone(), &self.a_shape)),
            Some(sum_to_shape(-g.clone(), &self.b_shape)),
        ]
    }
}

pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    let out = kernels::arithmetic::sub(a, b);
    out.with_grad_fn(vec![a.clone(), b.clone()], || SubBackward {
        a_shape: a.shape(),
        b_shape: b.shape(),
    })
}

//    --------------    //
//    MULTIPLICATION    //
//    --------------    //

/// d(a * b)/da = b, d(a * b)/db = a
struct MulBackward {
    a: Tensor,
    b: Tensor,
}
impl GradFn for MulBackward {
    fn name(&self) -> &'static str {
        "Mul"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![
            Some(sum_to_shape(g.clone() * self.b.clone(), &self.a.shape())),
            Some(sum_to_shape(g.clone() * self.a.clone(), &self.b.shape())),
        ]
    }
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    let out = kernels::arithmetic::mul(a, b);
    out.with_grad_fn(vec![a.clone(), b.clone()], || MulBackward {
        a: a.clone(),
        b: b.clone(),
    })
}

//    --------    //
//    DIVISION    //
//    --------    //

/// d(a / b)/da = 1 / b, d(a / b)/db = -a / b^2
struct DivBackward {
    a: Tensor,
    b: Tensor,
}
impl GradFn for DivBackward {
    fn name(&self) -> &'static str {
        "Div"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let (a, b) = (self.a.clone(), self.b.clone());
        vec![
            Some(sum_to_shape(g.clone() / b.clone(), &a.shape())),
            Some(sum_to_shape(
                -(g.clone() * a) / b.clone().pow(2.),
                &b.shape(),
            )),
        ]
    }
}

pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    let out = kernels::arithmetic::div(a, b);
    out.with_grad_fn(vec![a.clone(), b.clone()], || DivBackward {
        a: a.clone(),
        b: b.clone(),
    })
}
