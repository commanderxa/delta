use crate::functional as F;
use delta_tensor::{Tensor, exp};

#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub enum Reduction {
    SUM,
    MEAN,
}

#[derive(Clone)]
pub struct MSELoss {
    reduction: Option<Reduction>,
}

impl MSELoss {
    pub fn new(reduction: Option<Reduction>) -> Self {
        Self {
            reduction: reduction,
        }
    }

    pub fn measure(&self, input: Tensor, target: Tensor) -> Tensor {
        let sq = (input - target).pow(2);
        match self.reduction {
            Some(Reduction::MEAN) => sq.mean(None, false),
            Some(Reduction::SUM) => sq.sum(None, false),
            None => sq,
        }
    }
}

impl Default for MSELoss {
    fn default() -> Self {
        Self::new(Some(Reduction::MEAN))
    }
}

/// Cross-entropy loss between logits and a target, like PyTorch's
/// `nn.CrossEntropyLoss`.
///
/// - `reduction`: `None` keeps one loss per sample, `SUM` adds them up,
///   `MEAN` averages them.
/// - `weight`: optional per-class weights of shape `[C]`.
#[derive(Clone)]
pub struct CrossEntropyLoss {
    reduction: Option<Reduction>,
    weight: Option<Tensor>,
}

impl CrossEntropyLoss {
    pub fn new(reduction: Option<Reduction>, weight: Option<Tensor>) -> Self {
        Self {
            reduction: reduction,
            weight: weight,
        }
    }

    /// Loss of `logits` (`[N, C]`, or `[C]` for one sample) against `target`.
    ///
    /// The target is either
    /// - class probabilities of the same shape as `logits` (one-hot or soft), or
    /// - class indices without the class dim (`[N]`, or `[]` for one sample),
    ///   stored as `f64` (`2.0` is class 2). These are turned into one-hot rows,
    ///   so both kinds go through the same formula:
    ///
    /// `l_n = -sum_c w_c * p_nc * log_softmax(x_n)_c`
    ///
    /// `log_softmax` subtracts each row's maximum first, so large logits do not
    /// overflow. With class indices and `weight`, `MEAN` divides by the weights
    /// of the target classes (`sum_n w[y_n]`), as PyTorch does; otherwise it
    /// divides by `N`.
    ///
    /// Panics if the target shape fits neither form.
    pub fn measure(&self, logits: Tensor, target: Tensor) -> Tensor {
        let shape = logits.shape();
        let c = *shape
            .last()
            .expect("cross entropy: input needs a class dim");

        // probabilities as they are; class indices → one-hot
        let (probs, from_indices) = if target.shape() == shape {
            (target, false)
        } else if target.shape() == shape[..shape.len() - 1] {
            (F::one_hot(&target, c as isize), true)
        } else {
            panic!(
                "cross entropy: target shape {:?} fits neither {:?} nor {:?}",
                target.shape(),
                shape,
                &shape[..shape.len() - 1]
            );
        };

        // optional per-class weight [C] broadcasts over [N, C]
        let probs_w = match &self.weight {
            Some(w) => probs.clone() * w.clone(),
            None => probs.clone(),
        };

        let bound = logits.clone() - logits.max(Some(-1), true);
        let lse = exp(&bound).sum(Some(-1), true).log();
        let log_softmax = bound - lse;
        let mut l = -probs_w.clone() * log_softmax; // TODO: log_softmax(logits.clone())

        l = l.sum(Some(-1), false);
        match self.reduction {
            None => l,
            Some(Reduction::SUM) => l.sum(None, false),
            // with class indices, PyTorch divides by the weights used: sum_n w[y_n]
            Some(Reduction::MEAN) if from_indices && self.weight.is_some() => {
                l.sum(None, false) / probs_w.sum(None, false)
            }
            Some(Reduction::MEAN) => l.mean(None, false),
        }
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self::new(Some(Reduction::MEAN), None)
    }
}
