use crate::{DType, Tensor};

#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Debug)]
/// Operations that are available to apply to `Value`.
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Sum {
        dim: Option<usize>,
        keepdim: bool,
    },
    Mean {
        dim: Option<usize>,
        keepdim: bool,
        count: usize,
    },
    Min {
        dim: Option<usize>,
        keepdim: bool,
    },
    Max {
        dim: Option<usize>,
        keepdim: bool,
    },
    Pow(i32),
    Exp(Tensor),
    Log(f64),
    MatMul,
    Cross,
    ReLU,
    Sigmoid,
    Softmax(Tensor, usize),
    Cat {
        dim: usize,
    },
    /// Same elements in the same logical order, new shape:
    /// `view`, `reshape`, `squeeze`, `unsqueeze`.
    View,
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    /// Size-1 dims stretched (stride 0) or new leading dims added.
    Expand,
    /// Conversion to another dtype; `from` is the input's dtype.
    Cast {
        from: DType,
    },
}

impl Op {
    /// The op's name without its arguments, e.g. `"Transpose"`; used for
    /// `grad_fn=<TransposeBackward>` when printing a tensor.
    pub fn name(&self) -> &'static str {
        match self {
            Op::Add => "Add",
            Op::Sub => "Sub",
            Op::Mul => "Mul",
            Op::Div => "Div",
            Op::Sum { .. } => "Sum",
            Op::Mean { .. } => "Mean",
            Op::Min { .. } => "Min",
            Op::Max { .. } => "Max",
            Op::Pow(_) => "Pow",
            Op::Exp(_) => "Exp",
            Op::Log(_) => "Log",
            Op::MatMul => "MatMul",
            Op::Cross => "Cross",
            Op::ReLU => "ReLU",
            Op::Sigmoid => "Sigmoid",
            Op::Softmax(..) => "Softmax",
            Op::Cat { .. } => "Cat",
            Op::View => "View",
            Op::Transpose { .. } => "Transpose",
            Op::Expand => "Expand",
            Op::Cast { .. } => "Cast",
        }
    }
}

impl std::fmt::Display for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Op::Add => write!(f, "Add"),
            Op::Sub => write!(f, "Sub"),
            Op::Mul => write!(f, "Mul"),
            Op::Div => write!(f, "Div"),
            Op::Sum { dim: _, keepdim: _ } => write!(f, "Sum"),
            Op::Mean {
                dim: _,
                keepdim: _,
                count: _,
            } => write!(f, "Mean"),
            Op::Min { dim: _, keepdim: _ } => write!(f, "Min"),
            Op::Max { dim: _, keepdim: _ } => write!(f, "Max"),
            Op::Pow(n) => write!(f, "Pow({n})"),
            Op::Exp(_) => write!(f, "Exp"),
            Op::Log(base) => write!(f, "Log({base})"),
            Op::MatMul => write!(f, "MatMul"),
            Op::Cross => write!(f, "Cross"),
            Op::ReLU => write!(f, "ReLU"),
            Op::Sigmoid => write!(f, "Sigmoid"),
            Op::Softmax(n, dim) => write!(f, "Softmax({n},{dim})"),
            Op::Cat { dim } => write!(f, "Cat({dim})"),
            Op::View => write!(f, "View"),
            Op::Transpose { dim0, dim1 } => write!(f, "Transpose({dim0},{dim1})"),
            Op::Expand => write!(f, "Expand"),
            Op::Cast { from: _ } => write!(f, "Cast"),
        }
    }
}
