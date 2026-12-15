//! Printing tensors, in PyTorch's style:
//!
//! ```text
//! tensor([[1., 2.],
//!         [3., 4.]], dtype=delta.float32, requires_grad=True)
//! ```
//!
//! - Values are formatted by dtype: floats with one shared style (`1.`,
//!   `0.1000` or `1.0000e+05`), integers as integers, bools as `True`/`False`.
//!   All elements are right-aligned to the same width.
//! - Rows wrap at 80 columns; tensors with more than 1000 elements show only
//!   the first and last 3 entries of each dimension, with `...` between.
//! - Suffixes, as in PyTorch: `dtype=` unless it is the default float dtype,
//!   `int64` or `bool`; `grad_fn=<..Backward>` for op results, otherwise
//!   `requires_grad=True` for leaves that require a gradient; `size=` for
//!   empty tensors with more than one dimension.

use std::fmt::{self, Display};

use crate::{DType, Tensor, default_dtype};

/// More elements than this: summarize (`...`), as PyTorch's `threshold`.
const THRESHOLD: usize = 1000;
/// Entries kept at each end of a summarized dimension (`edgeitems`).
const EDGE_ITEMS: usize = 3;
/// Rows of the last dimension wrap at this column (`linewidth`).
const LINE_WIDTH: usize = 80;
const PREFIX: &str = "tensor(";

impl Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shape = self.shape();
        let values = self.to_vec();
        let dtype = self.dtype();
        let summarize = values.len() > THRESHOLD;

        let body = if shape.is_empty() {
            Style::new(dtype, &values).format(values[0])
        } else if values.is_empty() {
            "[]".to_string()
        } else {
            let mut shown = Vec::new();
            shown_values(&values, &shape, summarize, &mut shown);
            let style = Style::new(dtype, &shown);
            let width = shown
                .iter()
                .map(|&v| style.format(v).len())
                .max()
                .unwrap_or(0);
            let printer = Printer {
                values: &values,
                shape: &shape,
                style,
                width,
                summarize,
            };
            printer.dim(0, 0, PREFIX.len())
        };

        let mut suffixes = Vec::new();
        if values.is_empty() && shape.len() > 1 {
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            suffixes.push(format!("size=({})", dims.join(", ")));
        }
        if dtype != default_dtype() && dtype != DType::I64 && dtype != DType::Bool {
            suffixes.push(format!("dtype=delta.{}", dtype.name()));
        }
        // views record their op even without a gradient: like PyTorch, show
        // `grad_fn` only when the tensor takes part in autograd
        if self.is_requires_grad() {
            match self.inner.borrow().grad_fn.as_ref() {
                Some(op) => suffixes.push(format!("grad_fn=<{}Backward>", op.name())),
                None => suffixes.push("requires_grad=True".to_string()),
            }
        }

        write!(f, "{PREFIX}{body}")?;
        for s in suffixes {
            write!(f, ", {s}")?;
        }
        write!(f, ")")
    }
}

/// How the elements of one tensor are written. Chosen once per tensor from
/// the values that are printed, so that all elements look alike.
#[derive(Clone, Copy)]
enum Style {
    Bool,
    Int,
    /// Floats that are all whole numbers: `1.`, `-3.`
    WholeFloat,
    /// `0.1000`
    Fixed,
    /// `1.0000e+05`
    Scientific,
}

impl Style {
    /// PyTorch's rules, over the finite non-zero magnitudes: scientific if
    /// the largest is above 1e8 or more than 1000 times the smallest (or,
    /// for non-whole values, the smallest is below 1e-4).
    fn new(dtype: DType, values: &[f64]) -> Self {
        if dtype == DType::Bool {
            return Style::Bool;
        }
        if !dtype.is_float() {
            return Style::Int;
        }
        let finite: Vec<f64> = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v != 0.0)
            .map(f64::abs)
            .collect();
        if finite.is_empty() {
            return Style::WholeFloat;
        }
        let max = finite.iter().copied().fold(f64::MIN, f64::max);
        let min = finite.iter().copied().fold(f64::MAX, f64::min);
        let wide = max / min > 1000.0 || max > 1e8;
        if finite.iter().all(|v| v.fract() == 0.0) {
            if wide {
                Style::Scientific
            } else {
                Style::WholeFloat
            }
        } else if wide || min < 1e-4 {
            Style::Scientific
        } else {
            Style::Fixed
        }
    }

    fn format(self, v: f64) -> String {
        match self {
            Style::Bool => (if v != 0.0 { "True" } else { "False" }).to_string(),
            Style::Int => format!("{}", v as i64),
            _ if v.is_nan() => "nan".to_string(),
            _ if v.is_infinite() => (if v > 0.0 { "inf" } else { "-inf" }).to_string(),
            Style::WholeFloat => format!("{v:.0}."),
            Style::Fixed => format!("{v:.4}"),
            Style::Scientific => {
                // Rust writes `1.0000e5`; PyTorch writes `1.0000e+05`
                let s = format!("{v:.4e}");
                let (mantissa, exp) = s.split_once('e').unwrap();
                let exp: i32 = exp.parse().unwrap();
                format!("{mantissa}e{exp:+03}")
            }
        }
    }
}

/// Indices along a dimension of size `n` that are printed, with `None` where
/// `...` goes.
fn shown_indices(n: usize, summarize: bool) -> Vec<Option<usize>> {
    if summarize && n > 2 * EDGE_ITEMS {
        (0..EDGE_ITEMS)
            .map(Some)
            .chain(std::iter::once(None))
            .chain((n - EDGE_ITEMS..n).map(Some))
            .collect()
    } else {
        (0..n).map(Some).collect()
    }
}

/// Collects the values that will be printed (all, or the summarized ones),
/// so the style and width are chosen from what is shown.
fn shown_values(values: &[f64], shape: &[usize], summarize: bool, out: &mut Vec<f64>) {
    let Some((&n, rest)) = shape.split_first() else {
        out.push(values[0]);
        return;
    };
    let block: usize = rest.iter().product();
    for i in shown_indices(n, summarize).into_iter().flatten() {
        shown_values(&values[i * block..(i + 1) * block], rest, summarize, out);
    }
}

struct Printer<'a> {
    values: &'a [f64],
    shape: &'a [usize],
    style: Style,
    width: usize,
    summarize: bool,
}

impl Printer<'_> {
    /// Formats dimension `dim` of the block starting at `offset`; its `[`
    /// is at column `col`, so nested rows start at `col + 1`.
    fn dim(&self, dim: usize, offset: usize, col: usize) -> String {
        let n = self.shape[dim];
        let block: usize = self.shape[dim + 1..].iter().product();
        let indent = " ".repeat(col + 1);
        let indices = shown_indices(n, self.summarize);

        if dim == self.shape.len() - 1 {
            // the last dimension: one row of elements, wrapped at LINE_WIDTH
            let items: Vec<String> = indices
                .iter()
                .map(|i| match i {
                    Some(i) => format!(
                        "{:>w$}",
                        self.style.format(self.values[offset + i]),
                        w = self.width
                    ),
                    None => "...".to_string(),
                })
                .collect();
            let per_line = ((LINE_WIDTH.saturating_sub(col + 1)) / (self.width + 2)).max(1);
            let lines: Vec<String> = items.chunks(per_line).map(|c| c.join(", ")).collect();
            return format!("[{}]", lines.join(&format!(",\n{indent}")));
        }

        // outer dimensions: one sub-block per line, with a blank line between
        // blocks of 3-D and higher (two for 4-D, ...), as in PyTorch
        let blank_lines = "\n".repeat(self.shape.len() - dim - 2);
        let separator = format!(",\n{blank_lines}{indent}");
        let parts: Vec<String> = indices
            .iter()
            .map(|i| match i {
                Some(i) => self.dim(dim + 1, offset + i * block, col + 1),
                None => "...".to_string(),
            })
            .collect();
        format!("[{}]", parts.join(&separator))
    }
}
