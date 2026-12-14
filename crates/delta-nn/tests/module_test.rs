//! `Module` / `Forward` and `#[derive(Module)]`.

use delta_nn::{Forward, Linear, Module, Parameter};
use delta_tensor::{Tensor, ones, tensor};

/// Number of elements of every parameter, in order: identifies parameters
/// without comparing random values.
fn sizes(m: &dyn Module) -> Vec<usize> {
    m.parameters().iter().map(|p| p.numel()).collect()
}

// ---------- Linear ----------

#[test]
fn linear_name_and_parameters() {
    let with_bias = Linear::new(3, 2, true);
    assert_eq!(with_bias.module_name(), "Linear");
    assert_eq!(sizes(&with_bias), vec![6, 2]); // weight, then bias
    assert!(with_bias.submodules().is_empty());

    let without_bias = Linear::new(3, 2, false);
    assert_eq!(sizes(&without_bias), vec![6]); // Option<Parameter>::None
}

#[test]
fn parameters_share_storage_with_the_layer() {
    // an optimizer writes through `parameters()`: the layer must see it
    let layer = Linear::new(2, 1, true);
    layer.parameters()[0].set_data(vec![7., 8.]);
    assert_eq!(layer.weight.to_vec(), vec![7., 8.]);
}

#[test]
fn linear_forward() {
    let layer = Linear::new(2, 1, false);
    let x = tensor(&[1., 2.], &[1, 2]);
    let w = layer.weight.to_vec();
    assert_eq!(layer.forward(&x).to_vec(), vec![w[0] + 2. * w[1]]);
}

// ---------- nested modules ----------

#[derive(Module)]
struct Mlp {
    #[module]
    hidden: Linear,
    #[module]
    out: Linear,
    scale: Parameter,
    // ignored: not a Parameter and not #[module]
    dropout: f64,
}

impl Forward for Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.out.forward(&self.hidden.forward(x)) * self.scale.0.clone() * (1. - self.dropout)
    }
}

fn mlp() -> Mlp {
    Mlp {
        hidden: Linear::new(4, 3, true),
        out: Linear::new(3, 1, false),
        scale: Parameter(ones(&[1])),
        dropout: 0.0,
    }
}

#[test]
fn parameters_are_own_then_submodules_recursively() {
    let m = mlp();
    assert_eq!(m.module_name(), "Mlp");
    // scale, then hidden (weight, bias), then out (weight)
    assert_eq!(sizes(&m), vec![1, 12, 3, 3]);
    assert_eq!(m.submodules().len(), 2);
    assert_eq!(m.submodules()[0].module_name(), "Linear");
}

#[test]
fn gradients_reach_every_parameter() {
    let m = mlp();
    m.forward(&ones(&[5, 4])).sum(None, false).backward();
    assert!(m.parameters().iter().all(|p| p.grad().is_some()));
}

#[derive(Module)]
struct Deep {
    #[module]
    inner: Mlp,
    #[module]
    head: Linear,
}

#[test]
fn parameters_recurse_through_several_levels() {
    let d = Deep {
        inner: mlp(),
        head: Linear::new(1, 1, true),
    };
    assert_eq!(sizes(&d), vec![1, 12, 3, 3, 1, 1]);
    assert_eq!(d.submodules().len(), 2);
}

// ---------- field shapes ----------

/// A chain of tensor-in/tensor-out layers: the case `Forward` exists for.
#[derive(Module)]
struct Chain {
    #[module]
    layers: Vec<Box<dyn Forward>>,
}

impl Forward for Chain {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.layers.iter().fold(x.clone(), |x, l| l.forward(&x))
    }
}

#[test]
fn vec_of_boxed_forward_submodules() {
    let chain = Chain {
        layers: vec![
            Box::new(Linear::new(4, 3, true)),
            Box::new(Linear::new(3, 2, true)),
        ],
    };
    assert_eq!(chain.submodules().len(), 2);
    assert_eq!(sizes(&chain), vec![12, 3, 6, 2]);
    assert_eq!(chain.forward(&ones(&[5, 4])).shape(), vec![5, 2]);
}

#[derive(Module)]
struct OptionalHead {
    #[module]
    body: Linear,
    #[module]
    head: Option<Linear>,
}

#[test]
fn option_submodule() {
    let some = OptionalHead {
        body: Linear::new(2, 2, false),
        head: Some(Linear::new(2, 1, false)),
    };
    assert_eq!(some.submodules().len(), 2);
    assert_eq!(sizes(&some), vec![4, 2]);

    let none = OptionalHead {
        body: Linear::new(2, 2, false),
        head: None,
    };
    assert_eq!(none.submodules().len(), 1);
    assert_eq!(sizes(&none), vec![4]);
}

#[derive(Module)]
struct ParameterContainers {
    list: Vec<Parameter>,
    pair: [Parameter; 2],
    maybe: Option<Parameter>,
}

#[test]
fn vec_array_and_option_of_parameters() {
    let m = ParameterContainers {
        list: vec![Parameter(ones(&[1])), Parameter(ones(&[2]))],
        pair: [Parameter(ones(&[3])), Parameter(ones(&[4]))],
        maybe: None,
    };
    assert_eq!(sizes(&m), vec![1, 2, 3, 4]);
}

#[derive(Module)]
struct Tuple(Parameter, #[module] Linear);

#[test]
fn tuple_struct() {
    let t = Tuple(Parameter(ones(&[1])), Linear::new(1, 1, true));
    assert_eq!(t.module_name(), "Tuple");
    assert_eq!(sizes(&t), vec![1, 1, 1]);
}

#[derive(Module)]
struct Wrapper<M: Module> {
    #[module]
    inner: M,
}

#[test]
fn generic_struct() {
    let w = Wrapper {
        inner: Linear::new(2, 3, true),
    };
    assert_eq!(w.module_name(), "Wrapper");
    assert_eq!(sizes(&w), vec![6, 3]);
}

#[derive(Module)]
struct NoParameters;

#[test]
fn unit_struct() {
    assert!(NoParameters.parameters().is_empty());
    assert!(NoParameters.submodules().is_empty());
}

#[test]
fn boxed_module_trait_objects() {
    let modules: Vec<Box<dyn Module>> = vec![Box::new(mlp()), Box::new(Linear::new(2, 2, true))];
    let total: usize = modules.iter().map(|m| m.parameters().len()).sum();
    assert_eq!(total, 4 + 2);
}
