use delta::{
    Tensor,
    nn::{Forward, Linear, MSELoss, Module},
    optim::{Adam, Optim},
};
use delta_optim::RMSProp;

fn main() {
    let epochs = 20;
    let criterion = MSELoss::default();
    let mlp = MLP::new([1, 1]);
    // other choices: SGD::new(mlp.parameters(), 1e-2),
    // Adagrad::new(mlp.parameters(), 1e-1), LION::new(mlp.parameters(), 1e-2, (0.9, 0.99))
    // let mut optim = Adam::new(mlp.parameters(), 1e-1, (0.9, 0.999));
    let mut optim = RMSProp::new(mlp.parameters(), 1e-1, 0.9);

    let data = vec![
        delta::tensor(&[1.], &[1, 1]),
        delta::tensor(&[2.], &[1, 1]),
        delta::tensor(&[3.], &[1, 1]),
        delta::tensor(&[4.], &[1, 1]),
        delta::tensor(&[5.], &[1, 1]),
        delta::tensor(&[6.], &[1, 1]),
        delta::tensor(&[7.], &[1, 1]),
        delta::tensor(&[8.], &[1, 1]),
        delta::tensor(&[9.], &[1, 1]),
        delta::tensor(&[10.], &[1, 1]),
    ];
    let targets = vec![
        delta::tensor(&[2. * 1.], &[1, 1]),
        delta::tensor(&[2. * 2.], &[1, 1]),
        delta::tensor(&[2. * 3.], &[1, 1]),
        delta::tensor(&[2. * 4.], &[1, 1]),
        delta::tensor(&[2. * 5.], &[1, 1]),
        delta::tensor(&[2. * 6.], &[1, 1]),
        delta::tensor(&[2. * 7.], &[1, 1]),
        delta::tensor(&[2. * 8.], &[1, 1]),
        delta::tensor(&[2. * 9.], &[1, 1]),
        delta::tensor(&[2. * 10.], &[1, 1]),
    ];

    let test_data = vec![
        delta::tensor(&[11.], &[1, 1]),
        delta::tensor(&[-2.], &[1, 1]),
    ];
    let test_targets = vec![
        delta::tensor(&[22.], &[1, 1]),
        delta::tensor(&[-4.], &[1, 1]),
    ];

    for epoch in 1..=epochs {
        let mut losses = 0.0;
        for (x, y) in data.iter().zip(targets.clone()) {
            optim.zero_grad();

            let x = x.clone();
            let y = y.clone();
            let out = mlp.forward(&x);
            let loss = criterion.measure(out, y);

            loss.backward();
            optim.step();

            losses += loss.item();
        }
        println!(
            "Epoch: {epoch}/{epochs} | loss: {:.10}",
            (losses / data.len() as f64)
        );
    }

    let mut training_res = vec![];
    let mut test_res = vec![];

    for (x, y) in data.iter().zip(targets.clone()) {
        let out = mlp.forward(x);
        let loss = criterion.measure(out.clone(), y.clone());
        loss.backward();
        training_res.push((out.item(), y.item()))
    }

    for (x, y) in test_data.iter().zip(test_targets.clone()) {
        let out = mlp.forward(x);
        let loss = criterion.measure(out.clone(), y.clone());
        loss.backward();
        test_res.push((out.item(), y.item()))
    }

    // println!("TRAINING RESULT: {:#?}", training_res);
    println!("TEST RESULT: {:#?}", test_res);
    // println!("MODEL: {:?}", mlp.parameters());
}

#[derive(Module)]
struct MLP {
    #[module]
    linear1: Linear,
}

impl MLP {
    pub fn new(features: [usize; 2]) -> Self {
        Self {
            linear1: Linear::new(features[0], features[1], true),
        }
    }
}

impl Forward for MLP {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.linear1.forward(x)
    }
}
