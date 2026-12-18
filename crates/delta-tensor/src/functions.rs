//! Differentiable functions: each op's forward (a kernel plus a graph node)
//! next to its backward (a struct implementing `GradFn`).
//!
//! A forward calls a kernel to compute the values, then attaches a `GradFn`
//! with `Tensor::with_grad_fn`. `Tensor::backward` walks the graph and calls
//! each node's `GradFn::backward`, which is written with ordinary tensor ops
//! (run under `no_grad`, so computing gradients records no graph).

pub mod aggregation;
pub mod arithmetic;
pub mod math;
pub mod product;
pub mod trig;
pub mod view;

use std::{cell::Cell, fmt};

use crate::Tensor;

/// The backward of one op, stored in the op's output as `grad_fn`.
///
/// An implementation saves only what its backward reads: shapes, dims, or
/// the op's *inputs*. Never save the op's output: the output owns its
/// `grad_fn`, so that would be an `Rc` cycle that is never freed.
pub trait GradFn {
    /// The op's name, shown as `grad_fn=<{name}Backward>`.
    fn name(&self) -> &'static str;

    /// Given the gradient of the op's output, returns the gradient of each
    /// input, in the order of the node's `prev`. `None` means the input
    /// gets no gradient. Each gradient must have its input's shape.
    fn backward(&self, grad: &Tensor) -> Vec<Option<Tensor>>;
}

impl fmt::Debug for dyn GradFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{}Backward>", self.name())
    }
}

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Whether ops record a graph (`false` inside `no_grad`).
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// Runs `f` without recording a graph, like PyTorch's `with torch.no_grad()`:
/// every op result inside has `requires_grad = false` and no `grad_fn`.
/// The previous mode comes back afterwards, even if `f` panics.
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|g| g.set(self.0));
        }
    }
    let _restore = Restore(GRAD_ENABLED.with(|g| g.replace(false)));
    f()
}

/// Reduces `grad` (an op's output gradient) to shape `to` (one of the op's
/// inputs) by summing over the dimensions that broadcasting stretched.
pub(crate) fn sum_to_shape(grad: Tensor, to: &[usize]) -> Tensor {
    if grad.shape() == to {
        return grad;
    }
    let mut g = grad;
    // 1. dimensions that broadcasting prepended: [3, 2] -> [2]
    for _ in 0..(g.shape().len() - to.len()) {
        g = g.sum(Some(0), false);
    }
    // 2. dimensions that were 1 in the input and got stretched: [3, 2] -> [1, 2]
    for (d, &size) in to.iter().enumerate() {
        if size == 1 && g.shape()[d] > 1 {
            g = g.sum(Some(d as isize), true);
        }
    }
    debug_assert_eq!(g.shape(), to, "sum_to_shape: ended with the wrong shape");
    g
}

/// The gradient of a reduction's input: `grad` (the output's gradient) put
/// back to `input_shape` by repeating it along the reduced dimensions.
/// `dim = None` means every dimension was reduced.
pub(crate) fn unreduce(grad: &Tensor, input_shape: &[usize], dim: Option<usize>) -> Tensor {
    // the output shape with keepdim: 1 at each reduced dimension
    let kept = match dim {
        None => vec![1; input_shape.len()],
        Some(d) => {
            let mut s = input_shape.to_vec();
            s[d] = 1;
            s
        }
    };
    grad.reshape(&kept).expand(input_shape)
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use crate::tensor;

    /// A `GradFn` that saved its own output would be an `Rc` cycle: the
    /// graph would never be freed. Dropping the output must free every
    /// node, so the leaf is the last owner of itself again.
    #[test]
    fn graph_is_freed_when_the_output_is_dropped() {
        let a = tensor(&[1., 2.], &[2]);
        let y = (a.exp() * a.clone()).log().sum(None, false);
        let node = Rc::downgrade(&y.inner);
        assert!(Rc::strong_count(&a.inner) > 1, "the graph should hold `a`");
        y.backward();
        drop(y);
        assert!(node.upgrade().is_none(), "the output node leaked");
        assert_eq!(Rc::strong_count(&a.inner), 1, "the graph leaked");
    }
}
