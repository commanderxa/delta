use crate::{
    Tensor,
    functions::{GradFn, sum_to_shape},
    kernels,
};

//    ---------------------    //
//    MATRIX MULTIPLICATION    //
//    ---------------------    //

/// For `c = a @ b` with `a: [.., m, n]` and `b: [n, p]`:
/// `da = dc @ bᵀ` and `db = aᵀ @ dc`, where the batch dims of `a` are
/// folded into its rows, so `db` sums over the batch.
struct MatMulBackward {
    a: Tensor,
    b: Tensor,
}
impl GradFn for MatMulBackward {
    fn name(&self) -> &'static str {
        "MatMul"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        let (n, p) = (self.b.shape()[0], self.b.shape()[1]);
        let rows = self.a.numel() / n;
        let da = kernels::product::matmul(g, &self.b.t());
        let db = kernels::product::matmul(
            &self.a.reshape(&[rows, n]).t(),
            &g.reshape(&[rows, p]),
        );
        vec![Some(da), Some(db)]
    }
}

/// Matrix product `a @ b`. `a` may have leading batch dimensions; `b` is a
/// matrix whose first dimension equals the last dimension of `a`.
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    let out = kernels::product::matmul(a, b);
    out.with_grad_fn(vec![a.clone(), b.clone()], || MatMulBackward {
        a: a.clone(),
        b: b.clone(),
    })
}

//    -------------    //
//    CROSS PRODUCT    //
//    -------------    //

/// For `c = a × b`: `g·(a × b) = a·(b × g) = b·(g × a)`, so
/// `da = b × g` and `db = g × a`, each reduced to its input's shape.
struct CrossBackward {
    a: Tensor,
    b: Tensor,
}
impl GradFn for CrossBackward {
    fn name(&self) -> &'static str {
        "Cross"
    }
    fn backward(&self, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![
            Some(sum_to_shape(
                kernels::product::cross(&self.b, g),
                &self.a.shape(),
            )),
            Some(sum_to_shape(
                kernels::product::cross(g, &self.a),
                &self.b.shape(),
            )),
        ]
    }
}

/// Cross product of 3-element vectors along the last dimension.
pub fn cross(a: &Tensor, b: &Tensor) -> Tensor {
    let out = kernels::product::cross(a, b);
    out.with_grad_fn(vec![a.clone(), b.clone()], || CrossBackward {
        a: a.clone(),
        b: b.clone(),
    })
}
