use delta::nn::{Forward, Linear, functional as F};

fn main() {
    let linear = Linear::new(20, 10, true);
    let x = delta::randn(&[2, 20]);
    println!("Weight:\n{}", linear.weight.0);
    println!("IN:\n{x}");
    let out = linear.forward(&x);
    println!("OUT:\n{out}");
    let out = F::sigmoid(out);
    println!("SIGMOID:\n{out}");
}
