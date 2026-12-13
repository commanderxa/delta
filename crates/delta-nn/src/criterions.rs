use delta_tensor::Tensor;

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

    pub fn measure(&self, input: Tensor, target: Tensor) -> Tensor {
        let sum = input.sum(Some(-1), false);
        let mut l = -(input / sum).log() * target;
        if let Some(w) = self.weight.clone() {
            l *= w;
        }
        if let Some(r) = self.reduction {
            return match r {
                Reduction::SUM => l.sum(Some(-1), false),
                Reduction::MEAN => l.mean(Some(-1), false),
            };
        }
        l
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self::new(Some(Reduction::MEAN), None)
    }
}
