#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use delta_nn::{self as nn, Module, functional as F};
    use delta_optim::{Optim, SGD};
    use delta_tensor::{ivalue, ivalue::IValue};

    #[test]
    fn zero_grad() {
        let a = nn::Parameter(delta_tensor::tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]));
        let b = nn::Parameter(delta_tensor::ones(&[2, 3]));
        let optim = SGD::new(vec![a.clone(), b.clone()], 1e-3);
        let c = delta_tensor::sum(&(a.0.clone() * b.0.clone()), None, false);
        c.backward();
        assert_ne!(a.grad().unwrap().to_vec().iter().sum::<f64>(), 0.0);
        assert_ne!(b.grad().unwrap().to_vec().iter().sum::<f64>(), 0.0);
        optim.step();
        optim.zero_grad();
        // dropped, like PyTorch's default `set_to_none=True`
        assert!(a.grad().is_none());
        assert!(b.grad().is_none());
    }

    #[test]
    fn sgd_skips_parameters_without_grad() {
        // `unused` is not part of the loss, so backward gives it no gradient
        let used = nn::Parameter(delta_tensor::tensor(&[1., 2.], &[2]));
        let unused = nn::Parameter(delta_tensor::tensor(&[3., 4.], &[2]));
        let optim = SGD::new(vec![used.clone(), unused.clone()], 0.1);
        used.0.clone().sum(None, false).backward();
        assert!(unused.grad().is_none());
        // must not panic, and must leave `unused` as it is
        optim.step();
        assert_eq!(unused.to_vec(), vec![3., 4.]);
        let w = used.to_vec();
        assert!((w[0] - 0.9).abs() < 1e-12 && (w[1] - 1.9).abs() < 1e-12);
    }

    #[test]
    fn sgd_minimize_and_maximize() {
        // L = sum(w * x) with x = [1, -2]: dL/dw = [1, -2]
        let step = |maximize: bool| {
            let w = nn::Parameter(delta_tensor::tensor(&[0.5, 0.5], &[2]));
            let mut optim = SGD::new(vec![w.clone()], 0.1);
            if maximize {
                optim.maximize();
            }
            let x = delta_tensor::tensor(&[1., -2.], &[2]);
            (w.0.clone() * x).sum(None, false).backward();
            optim.step();
            w.to_vec()
        };
        // descend: w - lr * grad
        let down = step(false);
        assert!((down[0] - 0.4).abs() < 1e-12 && (down[1] - 0.7).abs() < 1e-12);
        // ascend: w + lr * grad
        let up = step(true);
        assert!((up[0] - 0.6).abs() < 1e-12 && (up[1] - 0.3).abs() < 1e-12);
    }

    #[test]
    fn optim_step() {
        let mlp = MLP::new([4, 1]);
        let optim = SGD::new(mlp.parameters(), 1e-1);
        optim.zero_grad();

        let x = delta_tensor::randn(&[10, 4]);
        let criterion = nn::MSELoss::default();

        let (args, kwargs) = ivalue![[x.clone()]];
        let mut out = mlp.forward(args, kwargs).unwrap_tensor();
        out = out.squeeze(&[]);
        let loss = criterion.measure(
            out.clone(),
            delta_tensor::tensor(&[1., 0., 1., 0., 1., 0., 1., 1., 0., 1.], &[10]),
        );

        loss.backward();

        let old_data = mlp
            .parameters()
            .clone()
            .iter()
            .map(|x| x.to_vec())
            .collect::<Vec<Vec<f64>>>();

        optim.step();

        let new_data = mlp
            .parameters()
            .clone()
            .iter()
            .map(|x| x.to_vec())
            .collect::<Vec<Vec<f64>>>();

        for i in 0..old_data.len() {
            println!("{:?}", old_data[i]);
            println!("{:?}\n", new_data[i]);
            assert_ne!(old_data[i], new_data[i])
        }
    }

    struct MLP {
        linear1: nn::Linear,
    }

    impl MLP {
        pub fn new(features: [usize; 2]) -> Self {
            Self {
                linear1: nn::Linear::new(features[0], features[1], true),
            }
        }
    }

    impl nn::Module for MLP {
        fn module_name(&self) -> String {
            "MLP".to_owned()
        }

        fn parameters(&self) -> Vec<nn::Parameter> {
            self.linear1.parameters()
        }

        fn forward(&self, args: Vec<IValue>, kwargs: HashMap<String, IValue>) -> IValue {
            let x = self.linear1.forward(args, kwargs).unwrap_tensor();
            IValue::Tensor(F::sigmoid(x))
        }
    }
}
