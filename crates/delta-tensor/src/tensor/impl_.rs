use crate::{Tensor, op::Op, tensor::storage::Storage};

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
    // gradients
    pub grad: Option<Vec<f64>>,
    // vector of the tensors that were used to produce this tensor
    pub prev: Vec<Tensor>,
    // operation that was used to produce this tensor
    pub op: Option<Op>,
}

#[allow(dead_code)]
impl TensorImpl {
    /// Create a new instance of the TensorImpl.
    pub fn new(data: Vec<f64>, shape: &[usize]) -> Self {
        TensorImpl::from_vec(data, shape)
    }

    /// Sets gradients to 0
    pub fn zero_grad(&mut self) {
        self.grad = Some(vec![0.0; self.numel()]);
    }

    /// Sets gradients to `None`
    pub fn grad_none(&mut self) {
        self.grad = None;
    }

    pub fn set_grad(&mut self, grad: Vec<f64>) {
        self.grad = Some(grad);
    }

    /// Creates a new contiguous leaf from `data` in row-major order.
    ///
    /// Panics if `data.len()` is not the product of `shape`.
    pub fn from_vec(data: Vec<f64>, shape: &[usize]) -> Self {
        let n = data.len();
        assert_eq!(
            n,
            shape.iter().product::<usize>(),
            "from_vec: {n} values do not fit shape {shape:?}"
        );
        Self {
            storage: Storage::new(data),
            shape: shape.to_vec(),
            stride: TensorImpl::contiguous_stride(shape),
            offset: 0,
            grad: Some(vec![0.0; n]),
            prev: vec![],
            op: None,
        }
    }

    /// Creates a new instance of the TensorImpl produced by any `Op`.
    pub fn from_op(data: Vec<f64>, shape: &[usize], prev: Vec<Tensor>, op: Op) -> Self {
        Self {
            prev,
            op: Some(op),
            ..Self::from_vec(data, shape)
        }
    }

    /// A view of `src`: a new node that shares `src`'s storage but reads it
    /// with its own `shape`, `stride` and `offset`. `op` tells backward how to
    /// map this view's gradient back to `src`.
    ///
    /// The view has a gradient only if `src` has one.
    pub fn view_of(
        src: &Tensor,
        shape: Vec<usize>,
        stride: Vec<usize>,
        offset: usize,
        op: Op,
    ) -> Self {
        let s = src.inner.borrow();
        let n = shape.iter().product();
        Self {
            storage: s.storage.clone(),
            grad: s.grad.as_ref().map(|_| vec![0.0; n]),
            shape,
            stride,
            offset,
            prev: vec![src.clone()],
            op: Some(op),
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

    pub fn add_to_grad(&mut self, g: &[f64]) {
        let grad = self.grad.as_mut().expect("add_to_grad: tensor has no grad");
        assert_eq!(grad.len(), g.len(), "add_to_grad: gradient length mismatch");
        for (pg, ng) in grad.iter_mut().zip(g) {
            *pg += ng;
        }
    }
}
