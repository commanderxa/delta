pub mod impl_;
pub mod init;
pub mod operations;
pub mod storage;

use std::{
    cell::RefCell,
    collections::HashSet,
    f64::consts::E,
    fmt::Display,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Range, Sub, SubAssign},
    rc::Rc,
};

use crate::{DType, backward::Backward, normalize_dim, op::Op, tensor};
use crate::tensor::storage::Storage;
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
    /// recording `Op::Cast`, so gradients flow back to `self`. Narrowing
    /// (e.g. f64 -> f16) rounds to the nearest representable value.
    pub fn to(&self, dtype: DType) -> Tensor {
        let from = self.dtype();
        if from == dtype {
            return self.clone(); // same node, no copy; PyTorch does this too
        }
        let t = self.inner.borrow();
        // values() reads a view in logical order, so transposed or expanded
        // tensors are cast as they appear, not as their storage is laid out.
        // Going through f64 is exact for every float dtype.
        let storage = Storage::from_f64(t.values(), dtype);
        let inner = TensorImpl::from_op_storage(
            storage,
            &self.shape(),
            vec![self.clone()],
            Op::Cast { from: from },
        );
        Tensor::new(inner)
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
        let dim = self.normalize_opt_dim(dim);
        let (data, shape) = self.sum_values(dim, keepdim);
        self.reduced(data, &shape, Op::Sum { dim, keepdim })
    }

    /// Mean of all elements (`dim = None`) or along `dim`. A negative `dim`
    /// counts from the end, as in PyTorch: `-1` is the last dimension.
    pub fn mean(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        let dim = self.normalize_opt_dim(dim);
        // number of elements averaged into each output value
        let count = match dim {
            None => self.numel(),
            Some(d) => self.shape()[d],
        };
        assert!(count > 0, "mean of empty tensor is undefined");
        let (mut data, shape) = self.sum_values(dim, keepdim);
        data.iter_mut().for_each(|v| *v /= count as f64);
        self.reduced(
            data,
            &shape,
            Op::Mean {
                dim,
                keepdim,
                count,
            },
        )
    }

    /// Smallest element (`dim = None`, a 0-D result) or smallest along `dim`.
    pub fn min(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        self.extremum(
            dim,
            keepdim,
            f64::INFINITY,
            |a, b| {
                if a.is_nan() {
                    a
                } else if b.is_nan() || b < a {
                    b
                } else {
                    a
                }
            },
            |dim, keepdim| Op::Min { dim, keepdim },
        )
    }

    /// Largest element (`dim = None`, a 0-D result) or largest along `dim`.
    pub fn max(&self, dim: Option<isize>, keepdim: bool) -> Tensor {
        self.extremum(
            dim,
            keepdim,
            f64::NEG_INFINITY,
            |a, b| {
                if a.is_nan() {
                    a
                } else if b.is_nan() || b > a {
                    b
                } else {
                    a
                }
            },
            |dim, keepdim| Op::Max { dim, keepdim },
        )
    }

    /// Shared body of `min` and `max`: `pick` keeps the smaller or larger
    /// of two values, starting from `init`.
    fn extremum(
        &self,
        dim: Option<isize>,
        keepdim: bool,
        init: f64,
        pick: fn(f64, f64) -> f64,
        op: fn(Option<usize>, bool) -> Op,
    ) -> Tensor {
        assert!(self.numel() > 0, "max/min of an empty tensor is undefined");
        let dim = self.normalize_opt_dim(dim);
        let (data, shape) = match dim {
            None => {
                let shape = if keepdim {
                    vec![1; self.shape().len()]
                } else {
                    vec![]
                };
                (vec![self.to_vec().into_iter().fold(init, pick)], shape)
            }
            Some(d) => self.reduce_dim(d, keepdim, init, pick),
        };
        self.reduced(data, &shape, op(dim, keepdim))
    }

    // ── reduction helpers ────────────────────────────────────────────────

    /// `dim` with negative values counted from the end (see `normalize_dim`).
    fn normalize_opt_dim(&self, dim: Option<isize>) -> Option<usize> {
        dim.map(|d| normalize_dim(d, self.shape().len()))
    }

    /// Values and shape of `sum`, shared with `mean`.
    fn sum_values(&self, dim: Option<usize>, keepdim: bool) -> (Vec<f64>, Vec<usize>) {
        match dim {
            None => (
                vec![self.to_vec().iter().sum()],
                self.all_reduced_shape(keepdim),
            ),
            Some(d) => self.reduce_dim(d, keepdim, 0.0, |a, b| a + b),
        }
    }

    /// Reduces along `dim` with `f`, starting from `init` in every slice.
    /// Returns the values (row-major) and the output shape.
    fn reduce_dim(
        &self,
        dim: usize,
        keepdim: bool,
        init: f64,
        f: impl Fn(f64, f64) -> f64,
    ) -> (Vec<f64>, Vec<usize>) {
        let shape = self.shape();
        let input = self.to_vec();
        // view the input as [outer, reduce, inner] and reduce the middle axis
        let outer: usize = shape[..dim].iter().product();
        let reduce = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();

        let mut out = vec![init; outer * inner];
        for o in 0..outer {
            for r in 0..reduce {
                for i in 0..inner {
                    let acc = &mut out[o * inner + i];
                    *acc = f(*acc, input[(o * reduce + r) * inner + i]);
                }
            }
        }
        (out, self.dim_reduced_shape(dim, keepdim))
    }

    /// Shape after reducing `dim`: kept as 1, or removed (a 1-D input then
    /// gives a 0-D result).
    fn dim_reduced_shape(&self, dim: usize, keepdim: bool) -> Vec<usize> {
        let mut shape = self.shape();
        if keepdim {
            shape[dim] = 1;
        } else {
            shape.remove(dim);
        }
        shape
    }

    /// Shape of `sum`/`mean` over all elements: all ones with `keepdim`,
    /// otherwise `[1]`.
    fn all_reduced_shape(&self, keepdim: bool) -> Vec<usize> {
        if keepdim {
            vec![1; self.shape().len().max(1)]
        } else {
            vec![1]
        }
    }

    /// Wraps a reduction result into a tensor that records `op` on `self`.
    fn reduced(&self, data: Vec<f64>, shape: &[usize], op: Op) -> Tensor {
        Tensor::new(TensorImpl::from_op(data, shape, vec![self.clone()], op))
    }

    /// Transpose
    ///
    /// This method transposes the tensor, it changes the shape.
    /// The rows become the columns and vice versa.
    ///
    /// E.g. if the shape was (2, 3) it will make (3, 2).
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Self {
        // 0-D and 1-D tensors have nothing to transpose
        if self.shape().len() < 2 {
            return self.clone();
        }
        let (mut shape, mut stride, offset) = self.layout();
        shape.swap(dim0, dim1);
        stride.swap(dim0, dim1);
        Self::new(TensorImpl::view_of(
            self,
            shape,
            stride,
            offset,
            Op::Transpose { dim0, dim1 },
        ))
    }

    /// Shape, stride and offset of this tensor, in one borrow.
    fn layout(&self) -> (Vec<usize>, Vec<usize>, usize) {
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
        assert_eq!(
            self.numel(),
            shape.iter().product(),
            "Length of the new shape: {} does not match the length of the old one: {}",
            shape.iter().product::<usize>(),
            self.numel()
        );
        // a view only reinterprets the shape, so the elements must already
        // lie in storage in row-major order (not transposed or expanded)
        assert!(
            self.inner.borrow().is_contiguous(),
            "view size is not compatible with size and stride of input tensor. Use .reshape(...) instead"
        );
        let offset = self.inner.borrow().offset;
        Self::new(TensorImpl::view_of(
            self,
            shape.to_vec(),
            TensorImpl::contiguous_stride(shape),
            offset,
            Op::View,
        ))
    }

    /// Reshapes the tensor.
    ///
    /// Tensor of shape (2, 3) might be reshaped to (3, 2), (6, 1), (1, 6).
    /// Tensor can be reshaped into any shape, only if the length of this shape
    /// is the same as the length of the previous shape.
    pub fn reshape(&self, shape: &[usize]) -> Self {
        assert_eq!(
            self.numel(),
            shape.iter().product(),
            "Length of the new shape: {} does not match the length of the old one: {}",
            shape.iter().product::<usize>(),
            self.numel()
        );
        // contiguous: share the storage
        if self.inner.borrow().is_contiguous() {
            return self.view(shape);
        }
        // otherwise copy the elements, in logical order, into new storage;
        // the logical order is unchanged, so backward is the same as `View`
        Self::new(TensorImpl::from_op(
            self.to_vec(),
            shape,
            vec![self.clone()],
            Op::View,
        ))
    }

    /// Inserts a dimension of size 1 at a specified location in shape.
    pub fn unsqueeze(&self, dim: usize) -> Self {
        let (mut shape, mut stride, offset) = self.layout();
        assert!(
            dim <= shape.len(),
            "Dimension out of range (expected range of [0, {}])",
            shape.len()
        );
        // a size-1 dim never moves the index, any stride works; reuse the
        // neighbour's so a contiguous tensor stays contiguous-looking
        let replica = if dim < shape.len() { stride[dim] } else { 1 };
        shape.insert(dim, 1);
        stride.insert(dim, replica);
        Self::new(TensorImpl::view_of(self, shape, stride, offset, Op::View))
    }

    /// Returns a tensor with all specified dimensions of shape of size 1 removed.
    ///
    /// * If `dim` is empty it performs removal across the whole shape.
    /// * If `dim` contains dimensions, then it only considers them.
    ///
    /// All the specified dimensions that are more than 1 it leaves as it is.
    pub fn squeeze(&self, dim: &[usize]) -> Self {
        let (mut shape, mut stride, offset) = self.layout();
        // dims to consider, removed from the back so earlier indices stay valid
        let mut dims: Vec<usize> = if dim.is_empty() {
            (0..shape.len()).collect()
        } else {
            dim.to_vec()
        };
        dims.sort_unstable();
        dims.dedup();
        for &d in dims.iter().rev() {
            if shape[d] == 1 {
                shape.remove(d);
                stride.remove(d);
            }
        }
        Self::new(TensorImpl::view_of(self, shape, stride, offset, Op::View))
    }

    /// Exponents each value of the `Tensor`.
    ///
    /// `exp(x)` => `e^(x)`.
    pub fn exp(&self) -> Tensor {
        let mut data = self.to_vec();
        for item in data.iter_mut() {
            *item = E.powf(*item);
        }
        let inner = TensorImpl::from_op(
            data,
            &self.shape(),
            vec![self.clone()],
            Op::Exp(self.clone()),
        );
        Tensor::new(inner)
    }

    fn log_with(&self, base: f64, f: fn(f64) -> f64) -> Tensor {
        let data = self.to_vec().into_iter().map(f).collect();
        let inner = TensorImpl::from_op(data, &self.shape(), vec![self.clone()], Op::Log(base));
        Tensor::new(inner)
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

    /// Exapnds tesnor along its dimensions.
    ///
    /// Takes new shape.
    pub fn expand(&self, new_shape: &[usize]) -> Self {
        assert!(
            self.shape().len() <= new_shape.len(),
            "The number of sizes provided ({:?}) must be equal or greater than the number of sizes in the tensor ({:?})",
            self.shape().len(),
            new_shape.len()
        );
        let (mut _old_shape, mut stride, offset) = self.layout();
        // check if batch dims have to be added in th front
        let dims_to_add = new_shape.len() - _old_shape.len();
        let mut old_shape: Vec<usize> = vec![1; dims_to_add];
        // push neccessary front batch dims
        for _ in 0..dims_to_add {
            stride.insert(0, stride.first().copied().unwrap_or(1));
        }
        // append the rest of the shape
        old_shape.append(&mut _old_shape);
        // check if sizes are consistent
        for i in (0..new_shape.len()).rev() {
            assert!(
                old_shape[i] == new_shape[i] || (old_shape[i] == 1),
                "The expanded size of the tensor ({}) must match the existing size ({}) at dimension ({})",
                new_shape[i],
                old_shape[i],
                i,
            );
            // set expanded dim strides to 0
            if old_shape[i] == 1 && new_shape[i] > 1 {
                stride[i] = 0;
            }
        }

        Self::new(TensorImpl::view_of(
            self,
            new_shape.to_vec(),
            stride,
            offset,
            Op::Expand,
        ))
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

    /// Powers the `Tensor`
    ///
    /// Accepts `n` integer in which the `Tensor` will be powered.
    ///
    /// For backpropagation it stores the `n` inside the `Op::Pow(n)`.
    pub fn pow(self, n: i32) -> Tensor {
        let data = self
            .to_vec()
            .iter()
            .map(|a| a.powi(n))
            .collect::<Vec<f64>>();
        let shape = self.shape();
        let inner = TensorImpl::from_op(data, &shape, vec![self], Op::Pow(n));
        Self::new(inner)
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
        for node in order.iter().rev() {
            // a node passes its gradient on only if it has an op and got one
            let op = {
                let t = node.inner.borrow();
                t.grad.as_ref().and(t.op.clone())
            };
            if let Some(op) = op {
                op.backward(node);
            }
        }
    }

    /// Backward private
    ///
    /// Evokes Backward function in all components of the computational graph
    fn _backward(&self) {
        let t = self.inner.borrow();
        if t.grad.is_some() && t.op.is_some() {
            t.op.as_ref().unwrap().backward(&self);
            if !t.prev.is_empty() {
                for prev in t.prev.clone() {
                    prev._backward()
                }
            }
        }
    }

    /// Multicast operation
    ///
    /// It ensures that the lower dimensions of the two tensors are the same if
    /// they are, then it performs the given operation elementwise, using the
    /// lower dimensional tensor as a convolution window.
    ///
    /// Accepts:
    /// * a: Tensor
    /// * b: Tensor
    /// * op: operation `Op`, permitted operations are `Add` and `Mul`
    ///
    /// Returns Tensor
    fn multicast_op(a: Tensor, b: Tensor, op: Op) -> Tensor {
        // expanded views are only used to compute the values
        let out = broadcast_shape(&a.shape(), &b.shape());
        let a_vals = a.expand(&out).to_vec();
        let b_vals = b.expand(&out).to_vec();

        let data = a_vals
            .iter()
            .zip(&b_vals)
            .map(|(&x, &y)| match op {
                Op::Add => x + y,
                Op::Sub => x - y,
                Op::Mul => x * y,
                Op::Div => x / y,
                _ => unreachable!(),
            })
            .collect();
        Self::new(TensorImpl::from_op(data, &out, vec![a, b], op))
    }

    /// Converts the tensor to a `String`, so that it can be printed.
    fn tensor_to_str(&self, tensor_str: String, level: usize, range: Range<usize>) -> String {
        let mut width = 1;
        for i in self.storage() {
            let s = (i.floor() as i64).to_string();
            if s.len() > width {
                width = s.len();
            }
        }
        width += 5;
        self._tensor_to_str(tensor_str, level, range, width)
    }

    /// Inner mechanics of converting `Tensor` into string
    fn _tensor_to_str(
        &self,
        tensor_str: String,
        level: usize,
        range: Range<usize>,
        width: usize,
    ) -> String {
        // the length of the range
        let len: usize = range.end - range.start;
        // the current dimension from the shape
        let dim = self.shape()[level];
        // convolution to iterate over the data
        let conv = len / dim;
        // the length of shape vector
        let shape_size = self.shape().len();
        let item = self.to_vec();
        // denote the start of the dimension
        let mut result = String::from("[");
        // iterate over the dimension => print a vector
        for i in (range.start..range.end).step_by(conv) {
            // if the dimension is the last one
            let mut spaces: usize = 0;
            if shape_size - 1 == level {
                let s = (item[i].floor() as i64).to_string();
                if s.len() < width {
                    spaces = width - (s.len() + 5);
                }
                for _ in 0..spaces {
                    result.push(' ');
                }
                let mut num = format!("{:.4}", item[i]);
                if i < self.shape()[level] - 1 {
                    num.push_str(", ");
                }
                result.push_str(num.as_str());
            }
            // if the iteration is over the last 2 dimensions => print a matrix
            else if shape_size - 2 == level {
                result.push('[');
                for j in 0..self.shape()[level + 1] {
                    let s = (item[i + j].floor() as i64).to_string();
                    if s.len() < width {
                        spaces = width - (s.len() + 5);
                    }
                    for _ in 0..spaces {
                        result.push(' ');
                    }
                    let mut num = format!("{:.4}", item[i + j]);
                    if j < self.shape()[level + 1] - 1 {
                        num.push_str(", ");
                    }
                    result.push_str(num.as_str());
                }
                // close the matrix and add indents for the following row (if exists)
                if i != range.end - conv {
                    result.push_str("],\n\t");
                    let space = String::from(" ").repeat(shape_size - 2);
                    result.push_str(space.as_str());
                } else {
                    result.push(']');
                }
            } else {
                // else, fall further into the next dimensions
                result.push_str(
                    self._tensor_to_str(tensor_str.clone(), level + 1, i..(i + conv), width)
                        .as_str(),
                );
                // make indents for following tensor (if exists)
                if i != range.end - conv {
                    result.push(',');
                    for _ in 0..(shape_size - (level + 3)) {
                        result.push('\n');
                    }
                    result.push_str("\n\n\t");
                    let space = String::from(" ").repeat(level);
                    result.push_str(space.as_str());
                }
            }
        }
        // denote the end of the dimension
        result.push(']');
        result
    }

    /// Concatenates a slice of tensors along the given dimension.
    /// All tensors must have the same shape except in the `dim` axis.
    pub fn cat(tensors: &[Tensor], dim: isize) -> Self {
        assert!(!tensors.is_empty(), "cat: need at least one tensor");
        let ndim = tensors[0].shape().len();
        // a negative `dim` counts from the end: -1 is the last dimension
        let dim = normalize_dim(dim, ndim);

        // Validate all shapes match except on `dim`
        for t in tensors.iter().skip(1) {
            assert_eq!(
                t.shape().len(),
                ndim,
                "cat: all tensors must have same number of dims"
            );
            for d in 0..ndim {
                if d != dim {
                    assert_eq!(
                        t.shape()[d],
                        tensors[0].shape()[d],
                        "cat: shape mismatch on dim {}",
                        d
                    );
                }
            }
        }

        // Compute output shape
        let mut out_shape = tensors[0].shape();
        out_shape[dim] = tensors.iter().map(|t| t.shape()[dim]).sum();

        // Collect contiguous data from each tensor
        let mut data = Vec::with_capacity(out_shape.iter().product());

        // Iterate over all positions except `dim`, then gather slices
        let outer: usize = out_shape[..dim].iter().product();
        let inner: usize = out_shape[dim + 1..].iter().product();

        let mut items = vec![];
        for t in tensors {
            items.push(t.to_vec());
        }
        for o in 0..outer {
            for (t, item) in tensors.iter().zip(&items) {
                let slice_len = t.shape()[dim] * inner;
                let offset = o * slice_len;
                data.extend_from_slice(&item[offset..offset + slice_len]);
            }
        }

        let inner_data = TensorImpl::from_op(data, &out_shape, tensors.to_vec(), Op::Cat { dim });
        Tensor::new(inner_data)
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
        Self::multicast_op(self, rhs, Op::Add)
    }
}

impl Sub for Tensor {
    type Output = Tensor;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::multicast_op(self, rhs, Op::Sub)
    }
}

impl Mul for Tensor {
    type Output = Tensor;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::multicast_op(self, rhs, Op::Mul)
    }
}

impl Div for Tensor {
    type Output = Tensor;

    fn div(self, rhs: Self) -> Self::Output {
        Self::multicast_op(self, rhs, Op::Div)
    }
}

impl Neg for Tensor {
    type Output = Tensor;

    fn neg(self) -> Self::Output {
        self * tensor(&[-1.0], &[1])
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

impl Display for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let shape = self.shape();
        // a 0-D tensor has no dimension to walk: print its single value,
        // with the same 4 decimals as the elements of other tensors
        if shape.is_empty() {
            return write!(f, "Tensor({:.4})", self.item());
        }
        let data = self.tensor_to_str(String::new(), 0, 0..shape.iter().product());
        write!(f, "Tensor({data})")
    }
}

// MACROS

#[macro_export]
#[doc(hidden)]
macro_rules! __tensor_shape {
    ( [ $( $elem:tt ),* $(,)? ] ) => {{
        let mut shape = vec![0usize];
        $(
            let child = $crate::__tensor_shape!($elem);
            if shape.len() == 1 {
                shape.extend_from_slice(&child);
            } else {
                assert_eq!(
                    &shape[1..],
                    child.as_slice(),
                    "tensor! rows must have consistent inner shapes"
                );
            }
            shape[0] += 1;
        )*
        shape
    }};
    ( & [ $( $elem:tt ),* $(,)? ] ) => {
        $crate::__tensor_shape!([ $( $elem ),* ])
    };
    ( $scalar:expr ) => {
        Vec::<usize>::new()
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! __tensor_flatten {
    ( $out:ident ; [ $( $elem:tt ),* $(,)? ] ) => {{
        $(
            $crate::__tensor_flatten!($out ; $elem);
        )*
    }};
    ( $out:ident ; & [ $( $elem:tt ),* $(,)? ] ) => {{
        $(
            $crate::__tensor_flatten!($out ; $elem);
        )*
    }};
    ( $out:ident ; $scalar:expr ) => {{
        $out.push(($scalar) as f64);
    }};
}

#[macro_export]
macro_rules! tensor {
    ($data:tt) => {{
        let shape = $crate::__tensor_shape!($data);
        let mut flat = Vec::new();
        $crate::__tensor_flatten!(flat; $data);
        $crate::tensor(&flat, &shape)
    }};
}

#[macro_export]
macro_rules! randn {
    ($($element:expr),+) => {{
        use rand::Rng;
        // get shape
        let mut shape = Vec::new();
        // fill the shape
        $(shape.push($element);)*;
        // pass the shape to the `randn` method
        $crate::randn(&shape)
    }};
    ($($element:expr,)*) => {{
        $crate::tensor::randn![$($element),*]
    }};
}

#[macro_export]
#[doc(hidden)]
macro_rules! count_shape {
    (@COUNT; $($element:expr),*) => {
        <[()]>::len(&[$($crate::count_shape![@SUBST; $element]),*])
    };
    (@SUBST; $_element:expr) => { () };
}

fn build_topo(node: &Tensor, visited: &mut HashSet<usize>, order: &mut Vec<Tensor>) {
    if visited.insert(Rc::as_ptr(&node.inner) as usize) {
        let prev = node.inner.borrow().prev.clone();
        for p in &prev {
            build_topo(p, visited, order);
        }
        order.push(node.clone());
    }
}
