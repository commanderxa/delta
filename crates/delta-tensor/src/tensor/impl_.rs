use std::rc::Rc;

use crate::{DType, Tensor, default_dtype, functions::GradFn, tensor::storage::Storage};

#[derive(Debug)]
/// # TensorImpl
///
/// ### This type holds the data of the tensor, and is an actual data.
///
/// `Tensor` holds a reference to it, allowing to use the same data.\
/// See the documentation for `Tensor`.
pub struct TensorImpl {
    // stored data
    // it is a single vector that is viewed regarding the shape
    pub storage: Storage,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
    pub offset: usize,
    // whether backward computes a gradient for this tensor
    pub requires_grad: bool,
    // gradient: `None` until backward first writes to it (created lazily)
    pub grad: Option<Tensor>,
    // vector of the tensors that were used to produce this tensor
    pub prev: Vec<Tensor>,
    // backward of the op that produced this tensor (None for leaves)
    pub grad_fn: Option<Rc<dyn GradFn>>,
}

#[allow(dead_code)]
impl TensorImpl {
    /// Create a new instance of the TensorImpl.
    pub fn new(data: Vec<f64>, shape: &[usize]) -> Self {
        TensorImpl::from_vec(data, shape)
    }

    /// Resets the gradient, like PyTorch's `zero_grad(set_to_none)`:
    /// `true` drops it (`None`), `false` fills an existing one with zeros.
    pub fn zero_grad(&mut self, set_to_none: bool) {
        if set_to_none {
            self.grad = None;
        } else if self.grad.is_some() {
            self.grad = Some(Self::grad_tensor(
                vec![0.0; self.numel()],
                &self.shape,
                self.dtype(),
            ));
        }
    }

    /// A tensor to hold a gradient: a leaf that does not require a gradient
    /// itself, so it never gets a gradient or records a graph of its own.
    /// It is stored as `dtype`, which callers set to the owning tensor's
    /// dtype, so that `x.grad().dtype() == x.dtype()` as in PyTorch.
    fn grad_tensor(data: Vec<f64>, shape: &[usize], dtype: DType) -> Tensor {
        Tensor::new(Self {
            requires_grad: false,
            ..Self::from_vec_dtype(data, shape, dtype)
        })
    }

    /// Sets gradients to `None`
    pub fn grad_none(&mut self) {
        self.grad = None;
    }

    pub fn set_grad(&mut self, grad: Tensor) {
        self.grad = Some(grad);
    }

    /// Creates a contiguous leaf from f64 `data`, stored as `dtype`.
    pub fn from_vec_dtype(data: Vec<f64>, shape: &[usize], dtype: DType) -> Self {
        Self::from_storage(Storage::from_f64(data, dtype), shape)
    }

    /// Creates a contiguous leaf around existing storage. The tensor takes
    /// the storage's dtype.
    ///
    /// Panics if `storage.len()` is not the product of `shape`.
    pub fn from_storage(storage: Storage, shape: &[usize]) -> Self {
        let n = storage.len();
        assert_eq!(
            n,
            shape.iter().product::<usize>(),
            "from_vec: {n} values do not fit shape {shape:?}"
        );
        Self {
            storage: storage,
            shape: shape.to_vec(),
            stride: TensorImpl::contiguous_stride(shape),
            offset: 0,
            requires_grad: true,
            grad: None,
            prev: vec![],
            grad_fn: None,
        }
    }

    /// Creates a new contiguous leaf from `data` in row-major order, stored
    /// as `default_dtype()`.
    ///
    /// Panics if `data.len()` is not the product of `shape`.
    pub fn from_vec(data: Vec<f64>, shape: &[usize]) -> Self {
        Self::from_vec_dtype(data, shape, default_dtype())
    }

    /// A view of `src`: a new tensor that shares `src`'s storage but reads it
    /// with its own `shape`, `stride` and `offset`. It is created as a leaf;
    /// the view op then links it to `src` with `Tensor::with_grad_fn`.
    pub fn view_of(src: &Tensor, shape: Vec<usize>, stride: Vec<usize>, offset: usize) -> Self {
        let s = src.inner.borrow();
        Self {
            storage: s.storage.clone(),
            requires_grad: s.requires_grad,
            grad: None,
            shape,
            stride,
            offset,
            prev: vec![],
            grad_fn: None,
        }
    }

    /// Whether the elements lie in storage in row-major order with no gaps,
    /// so that the logical order and the storage order agree.
    pub fn is_contiguous(&self) -> bool {
        // dims of size 1 never move the index, so their stride is irrelevant
        let expected = Self::contiguous_stride(&self.shape);
        self.shape
            .iter()
            .zip(self.stride.iter().zip(&expected))
            .all(|(&size, (s, e))| size == 1 || s == e)
    }

    /// Row-major strides for a contiguous tensor of `shape`.
    pub(crate) fn contiguous_stride(shape: &[usize]) -> Vec<usize> {
        let mut stride = vec![1; shape.len()];
        // compute stride
        for i in (0..shape.len().saturating_sub(1)).rev() {
            stride[i] = shape[i + 1] * stride[i + 1];
        }
        stride
    }

    /// Number of logical elements: product of `shape`.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Position in `storage` of the element at multi-index `idx`:
    /// `offset + Σ idx[d] * stride[d]`.
    pub fn storage_index(&self, idx: &[usize]) -> usize {
        debug_assert_eq!(
            idx.len(),
            self.shape.len(),
            "storage_index: wrong number of indices"
        );
        self.offset
            + self
                .stride
                .iter()
                .zip(idx)
                .map(|(s, i)| s * i)
                .sum::<usize>()
    }

    /// All elements in logical (row-major) order.
    ///
    /// Walks every multi-index of `shape` in row-major order and reads the
    /// element it points to through `storage_index`, so it works for any
    /// layout: transposed, expanded (stride 0) or offset views.
    pub fn values(&self) -> Vec<f64> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        // current multi-index, starts at [0, 0, ..., 0]
        let mut idx = vec![0; self.shape.len()];
        // `n` is 0 if any dim is 0 (empty tensor), and 1 for shape `[]`
        // (a scalar: `idx` is empty and `storage_index` returns `offset`)
        for _ in 0..n {
            out.push(self.storage.get(self.storage_index(&idx)));
            // advance `idx` like an odometer: bump the last dim, and when it
            // reaches its size, reset it to 0 and carry into the dim before
            for d in (0..idx.len()).rev() {
                idx[d] += 1;
                if idx[d] < self.shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    /// Adds `g` (in logical order) to the gradient.
    ///
    /// The first contribution becomes the gradient; later ones are summed
    /// into a new tensor, so a gradient tensor is never modified in place
    /// (another node may hold the same one). Does nothing if the tensor
    /// does not require a gradient.
    ///
    /// The sum is computed in f64 and then stored in this tensor's dtype, so
    /// for a narrow dtype (f16, bf16) each accumulation rounds, like PyTorch.
    pub fn add_to_grad(&mut self, g: Vec<f64>) {
        if !self.requires_grad {
            return;
        }
        assert_eq!(
            self.numel(),
            g.len(),
            "add_to_grad: gradient length mismatch"
        );
        let sum = match self.grad.take() {
            None => g,
            Some(acc) => acc.to_vec().iter().zip(&g).map(|(a, b)| a + b).collect(),
        };
        self.grad = Some(Self::grad_tensor(sum, &self.shape, self.dtype()));
    }

    /// The element type of the underlying storage.
    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }
}
