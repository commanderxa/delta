mod display;
pub mod impl_;
pub mod init;
pub mod operations;
pub mod storage;

use std::{
    cell::RefCell,
    collections::HashSet,
    f64::consts::E,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Range, Sub, SubAssign},
    rc::Rc,
};

use crate::{
    DType,
    functions::{self, GradFn, is_grad_enabled, no_grad},
    tensor,
};
use crate::{element::Element, tensor::storage::Storage};
use impl_::TensorImpl;

type TensorImplRef = Rc<RefCell<TensorImpl>>;

#[derive(Clone, Debug)]
/// # Tensor
///
/// ### Holds the reference to the inner data inside.
///
/// See the documentation for `TensorImpl`.
pub struct Tensor {
    pub(crate) inner: TensorImplRef,
}

impl Tensor {
    /// Creates a new instance of a `Tensor`.
    pub fn new(inner: TensorImpl) -> Self {
        Self {
            inner: Rc::new(RefCell::new(inner)),
        }
    }

    /// Returns the shape of the tensor as vector.
    pub fn shape(&self) -> Vec<usize> {
        self.inner.borrow().shape.clone()
    }

    /// A new leaf tensor that takes ownership of `data` (row-major).
    pub fn from_vec(data: Vec<f64>, shape: &[usize]) -> Self {
        Self::new(TensorImpl::from_vec(data, shape))
    }

    /// A new leaf tensor from typed `data` (row-major); the dtype comes from
    /// the element type, e.g. `Vec<f32>` gives `DType::F32`.
    ///
    /// Panics if `data.len()` is not the product of `shape`.
    pub fn from_vec_typed<T: Element>(data: Vec<T>, shape: &[usize]) -> Self {
        Self::new(TensorImpl::from_storage(Storage::new_typed(data), shape))
    }

    /// Returns the total length of the vector. It obtains the length by taking
    /// the product of the shape of the tensor.
    ///
    /// E.g. if the shape of the tensor is (3, 2, 3), then the length is
    /// (3 * 2 * 3) => 18.
    pub fn numel(&self) -> usize {
        let t = self.inner.borrow();
        t.numel()
    }

    /// Returns the data of `Tensor` as it is stored.
    pub fn storage(&self) -> Vec<f64> {
        self.inner.borrow().storage.to_vec()
    }

    /// The element type of the tensor's storage.
    pub fn dtype(&self) -> DType {
        self.inner.borrow().dtype()
    }

    /// Fills the given empty tensor with a values with an inputted range. It
    /// also sets the gradients to 0.
    ///
    /// E.g. if the range is (-1.0..1.0) then each value in the tensor will be
    /// between -1 and 1.
    pub(crate) fn fill_tensor(tensor: &mut TensorImpl, range: Range<f64>) {
        for i in 0..tensor.storage.len() {
            let data = rand::random_range(range.clone());
            tensor.storage.set(i, data);
        }
    }

    /// Returns an owned copy of tensor strides
    pub fn stride(&self) -> Vec<usize> {
        self.inner.borrow().stride.clone()
    }

    /// Returns the elements of the tensor in logical (row-major) order.
    pub fn to_vec(&self) -> Vec<f64> {
        self.inner.borrow().values()
    }

    /// Returns the tensor converted to `dtype`, like PyTorch's `.to(dtype)`.
    ///
    /// If the tensor already has `dtype`, it is returned as is (the same
    /// node, no copy). Otherwise the result is a new contiguous tensor
    /// with a `CastBackward` grad_fn, so gradients flow back to `self`. Narrowing
    /// (e.g. f64 -> f16) rounds to the nearest representable value.
    pub fn to(&self, dtype: DType) -> Tensor {
        functions::view::to(self, dtype)
    }

    /// The value of a one-element tensor, as in PyTorch.
    ///
    /// Panics unless the tensor has exactly one element.
    pub fn item(&self) -> f64 {
        let t = self.inner.borrow();
        let n = t.numel();
        assert_eq!(
            n, 1,
            "item: a Tensor with {n} elements cannot be converted to a scalar"
        );
        // with one element every index is 0, so it sits at `offset`
        t.storage.get(t.offset)
    }

    /// Defines the `Tensor` behavior.
    ///
    /// The tensor property `requires_grad` is `true` by default, which means
    /// that backward computes a gradient for the `Tensor`. Setting it to
    /// `false` also drops any gradient it has.
    pub fn requires_grad(self, value: bool) -> Self {
        {
            let mut t = self.inner.borrow_mut();
            t.requires_grad = value;
            if !value {
                t.grad = None;
            }
        }
        self
    }

    /// Whether backward computes a gradient for this tensor.
    pub fn is_requires_grad(&self) -> bool {
        self.inner.borrow().requires_grad
    }

    /// Sums all elements (`dim = None`) or along `dim`. A negative `dim`
    /// counts from the end, as in PyTorch: `-1` is the last dimension.
    pub fn sum(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        functions::aggregation::sum(self, dim, keepdim)
    }

    /// Mean of all elements (`dim = None`) or along `dim`. A negative `dim`
    /// counts from the end, as in PyTorch: `-1` is the last dimension.
    pub fn mean(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        functions::aggregation::mean(self, dim, keepdim)
    }

    /// Smallest element (`dim = None`, a 0-D result) or smallest along `dim`.
    pub fn min(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        functions::aggregation::min(self, dim, keepdim)
    }

    /// Largest element (`dim = None`, a 0-D result) or largest along `dim`.
    pub fn max(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        functions::aggregation::max(self, dim, keepdim)
    }

    /// Transpose
    ///
    /// This method transposes the tensor, it changes the shape.
    /// The rows become the columns and vice versa.
    ///
    /// E.g. if the shape was (2, 3) it will make (3, 2).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        functions::view::transpose(self, dim0, dim1)
    }

    /// Concatenates `tensors` along `dim`. All tensors must have the same
    /// shape except in `dim`; a negative `dim` counts from the end.
    pub fn cat(tensors: &[Tensor], dim: isize) -> Tensor {
        functions::aggregation::cat(tensors, dim)
    }

    /// How many `Tensor` handles (including graph nodes' `prev` lists) point
    /// at this node. Only for tests that check a graph is freed: a node that
    /// leaked through an `Rc` cycle keeps its inputs' counts above 1.
    #[doc(hidden)]
    pub fn ref_count(&self) -> usize {
        std::rc::Rc::strong_count(&self.inner)
    }

    /// A tensor that shares this tensor's storage and layout but is cut out
    /// of the graph: no `grad_fn`, no `prev`, `requires_grad = false`. Like
    /// PyTorch's `detach()`. Nothing is copied, so a later `set_data` on
    /// one is seen by the other.
    ///
    /// A `GradFn` that needs its op's output saves `out.detach()`: the
    /// detached node does not point back at the output, so there is no
    /// `Rc` cycle (saving `out.clone()` would be one: the same node).
    pub fn detach(&self) -> Tensor {
        let (shape, stride, offset) = self.layout();
        Tensor::new(TensorImpl {
            requires_grad: false,
            ..TensorImpl::view_of(self, shape, stride, offset)
        })
    }

    /// Shape, stride and offset of this tensor, in one borrow.
    pub(crate) fn layout(&self) -> (Vec<usize>, Vec<usize>, usize) {
        let t = self.inner.borrow();
        (t.shape.clone(), t.stride.clone(), t.offset)
    }

    /// Expects input to be <= 2D and transposes 0 and 1 dims.
    ///
    /// 0D and 1D tensors are returned without any transpose performed
    pub fn t(&self) -> Self {
        self.transpose(0, 1)
    }

    /// Returns the tensor of the new shape.
    ///
    /// Tensor of shape (2, 3) might be viewed as (3, 2), (6, 1), (1, 6).
    /// Tensor can be viewed as any shape, only if the length of this shape is
    /// the same as the length of the previous shape.
    pub fn view(&self, shape: &[usize]) -> Self {
        functions::view::view(self, shape)
    }

    /// Reshapes the tensor.
    ///
    /// Tensor of shape (2, 3) might be reshaped to (3, 2), (6, 1), (1, 6).
    /// Tensor can be reshaped into any shape, only if the length of this shape
    /// is the same as the length of the previous shape.
    pub fn reshape(&self, shape: &[usize]) -> Self {
        functions::view::reshape(self, shape)
    }

    /// Inserts a dimension of size 1 at a specified location in shape.
    pub fn unsqueeze(&self, dim: usize) -> Self {
        functions::view::unsqueeze(self, dim)
    }

    /// Returns a tensor with all specified dimensions of shape of size 1 removed.
    ///
    /// * If `dim` is empty it performs removal across the whole shape.
    /// * If `dim` contains dimensions, then it only considers them.
    ///
    /// All the specified dimensions that are more than 1 it leaves as it is.
    pub fn squeeze(&self, dim: &[usize]) -> Self {
        functions::view::squeeze(self, dim)
    }

    /// Exponents each value of the `Tensor`.
    ///
    /// `exp(x)` => `e^(x)`.
    pub fn exp(&self) -> Tensor {
        functions::math::exp(self)
    }

    fn log_with(&self, base: f64, f: fn(f64) -> f64) -> Tensor {
        functions::math::log(self, base, f)
    }

    pub fn log(&self) -> Tensor {
        self.log_with(E, f64::ln)
    }

    pub fn log2(&self) -> Tensor {
        self.log_with(2.0, f64::log2)
    }

    pub fn log10(&self) -> Tensor {
        self.log_with(10.0, f64::log10)
    }

    /// Sine of every element (in radians).
    pub fn sin(&self) -> Tensor {
        functions::trig::sin(self)
    }

    /// Cosine of every element (in radians).
    pub fn cos(&self) -> Tensor {
        functions::trig::cos(self)
    }

    /// Tangent of every element (in radians).
    pub fn tan(&self) -> Tensor {
        functions::trig::tan(self)
    }

    /// `-1`, `0` or `1` by the sign of every element, as in PyTorch
    /// (`sign(0) = 0`, `NaN` stays `NaN`). Its gradient is zero.
    pub fn sign(&self) -> Tensor {
        functions::trig::sign(self)
    }

    /// Exapnds tesnor along its dimensions.
    ///
    /// Takes new shape.
    pub fn expand(&self, new_shape: &[usize]) -> Self {
        functions::view::expand(self, new_shape)
    }

    /// Add a `Vec<f64>` value to the gradient inside the `TensorImpl`.
    pub(crate) fn add_to_grad(&self, data: Vec<f64>) {
        self.inner.borrow_mut().add_to_grad(data);
    }

    /// Resets the gradient: `set_to_none = true` drops it (PyTorch's
    /// default), `false` fills an existing gradient with zeros.
    pub fn zero_grad(&self, set_to_none: bool) {
        self.inner.borrow_mut().zero_grad(set_to_none);
    }

    /// The gradient: `None` until backward has written to it.
    pub fn grad(&self) -> Option<Tensor> {
        self.inner.borrow().grad.clone()
    }

    /// Replace current data inside the tensor with new `data`
    pub fn set_data(&self, data: Vec<f64>) {
        self.inner.borrow().storage.replace(data);
    }

    /// `x^n` for every element. `n` may be fractional (`pow(0.5)` is the
    /// square root); a negative base with a fractional `n` gives NaN, as
    /// in `f64::powf`. Backward: `n * x^(n-1)`.
    pub fn pow(self, n: f64) -> Tensor {
        functions::math::pow(&self, n)
    }

    /// Square root of every element, as `pow(0.5)`. NaN for negative
    /// elements; the gradient `0.5 / sqrt(x)` is infinite at 0.
    pub fn sqrt(self) -> Tensor {
        self.pow(0.5)
    }

    /// Turns an op's freshly computed result (a leaf from a kernel) into a
    /// graph node: records the op's inputs in `prev` and its backward as
    /// `grad_fn`. `make` runs, and the node is kept, only if some input
    /// requires a gradient and grad mode is on (see `no_grad`); otherwise
    /// the result is a plain tensor with `requires_grad = false`.
    ///
    /// Public so that other crates can define their own differentiable ops
    /// (as `delta-nn` does for `relu`), like PyTorch's `autograd.Function`.
    pub fn with_grad_fn<F, G>(self, prev: Vec<Tensor>, make: F) -> Tensor
    where
        F: FnOnce() -> G,
        G: GradFn + 'static,
    {
        let needs_grad = is_grad_enabled() && prev.iter().any(Tensor::is_requires_grad);
        {
            let mut t = self.inner.borrow_mut();
            t.requires_grad = needs_grad;
            if needs_grad {
                t.prev = prev;
                t.grad_fn = Some(Rc::new(make()));
            } else {
                t.prev = vec![];
                t.grad_fn = None;
            }
        }
        self
    }

    /// Backward
    ///
    /// Computes the gradients of all the tensors that have been interacting and
    /// have `requires_grad` set to `true`.
    pub fn backward(&self) {
        assert!(
            self.numel() == 1,
            "grad can be implicitly created only for scalar outputs"
        );
        assert!(
            self.is_requires_grad(),
            "backward: the tensor does not require grad and has no graph"
        );

        let mut visited = HashSet::new();
        let mut order = Vec::new();
        build_topo(self, &mut visited, &mut order);

        self.add_to_grad(vec![1.0]);
        // gradients are computed with ordinary tensor ops: record no graph
        no_grad(|| {
            for node in order.iter().rev() {
                // a node passes its gradient on only if it has a grad_fn and
                // got a gradient; clone them out so no borrow is held while
                // `backward` runs
                let (grad, grad_fn, prev) = {
                    let t = node.inner.borrow();
                    (t.grad.clone(), t.grad_fn.clone(), t.prev.clone())
                };
                let (Some(grad), Some(grad_fn)) = (grad, grad_fn) else {
                    continue;
                };
                let grads = grad_fn.backward(&grad);
                assert_eq!(
                    grads.len(),
                    prev.len(),
                    "{}Backward returned {} gradients for {} inputs",
                    grad_fn.name(),
                    grads.len(),
                    prev.len()
                );
                for (input, g) in prev.iter().zip(grads) {
                    if let Some(g) = g {
                        debug_assert_eq!(
                            g.shape(),
                            input.shape(),
                            "{}Backward: gradient shape does not match its input",
                            grad_fn.name()
                        );
                        input.add_to_grad(g.to_vec());
                    }
                }
            }
        });
    }
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    let diff: isize = a.len() as isize - b.len() as isize;
    let obj = if diff > 0 { &mut b } else { &mut a };
    for _ in 0..diff.unsigned_abs() {
        obj.insert(0, 1);
    }
    let mut out = vec![];
    for i in 0..a.len() {
        let a_dim = a[a.len() - 1 - i];
        let b_dim = b[b.len() - 1 - i];
        if a_dim == b_dim {
            out.push(a_dim);
        } else if a_dim == 1 {
            out.push(b_dim);
        } else if b_dim == 1 {
            out.push(a_dim);
        } else {
            panic!(
                "Tensor `a` (shape: {a:?}) and `b` (shape: {b:?}) cannot be broadcasted together."
            )
        }
    }
    out.reverse();
    out
}

impl Add for Tensor {
    type Output = Tensor;

    fn add(self, rhs: Self) -> Self::Output {
        functions::arithmetic::add(&self, &rhs)
    }
}

impl Sub for Tensor {
    type Output = Tensor;

    fn sub(self, rhs: Self) -> Self::Output {
        functions::arithmetic::sub(&self, &rhs)
    }
}

impl Mul for Tensor {
    type Output = Tensor;

    fn mul(self, rhs: Self) -> Self::Output {
        functions::arithmetic::mul(&self, &rhs)
    }
}

impl Div for Tensor {
    type Output = Tensor;

    fn div(self, rhs: Self) -> Self::Output {
        functions::arithmetic::div(&self, &rhs)
    }
}

impl Neg for Tensor {
    type Output = Tensor;

    fn neg(self) -> Self::Output {
        self * -1.0
    }
}

macro_rules! impl_scalar_op {
    ($trait:ident, $method:ident, $atrait:ident, $amethod:ident, $op:tt, $($t:ty),+) => {

        impl $atrait<Tensor> for Tensor {
            fn $amethod(&mut self, rhs: Tensor) {
                *self = self.clone() $op rhs;
            }
        }

        $(
            impl $trait<$t> for Tensor {
                type Output = Tensor;
                fn $method(self, rhs: $t) -> Self::Output {
                    self $op tensor(&[rhs as f64], &[]).requires_grad(false)
                }
            }

            impl $atrait<$t> for Tensor {
                fn $amethod(&mut self, rhs: $t) {
                    *self = self.clone() $op rhs;
                }
            }

            impl $trait<Tensor> for $t {
                type Output = Tensor;

                fn $method(self, rhs: Tensor) -> Tensor {
                    tensor(&[self as f64], &[]).requires_grad(false) $op rhs
                }
            }
        )+
    };
}

impl_scalar_op!(Add, add, AddAssign, add_assign, +, i32, i64, f32, f64, usize);
impl_scalar_op!(Sub, sub, SubAssign, sub_assign, -, i32, i64, f32, f64, usize);
impl_scalar_op!(Mul, mul, MulAssign, mul_assign, *, i32, i64, f32, f64, usize);
impl_scalar_op!(Div, div, DivAssign, div_assign, /, i32, i64, f32, f64, usize);

fn build_topo(node: &Tensor, visited: &mut HashSet<usize>, order: &mut Vec<Tensor>) {
    if visited.insert(Rc::as_ptr(&node.inner) as usize) {
        let prev = node.inner.borrow().prev.clone();
        for p in &prev {
            build_topo(p, visited, order);
        }
        order.push(node.clone());
    }
}
