use delta_tensor::{Tensor, op::Op, tensor::tensor_data::TensorData};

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

    pub fn measure(&self, a: Tensor, b: Tensor) -> Tensor {
        let sq = (a - b).pow(2);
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
}

impl CrossEntropyLoss {
    pub fn new(reduction: Option<Reduction>) -> Self {
        Self {
            reduction: reduction,
        }
    }

    pub fn measure(&self, a: Tensor, b: Tensor) -> Tensor {
        todo!()
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self::new(Some(Reduction::MEAN))
    }
}
