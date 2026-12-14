use delta_tensor::Tensor;

use crate::Parameter;

/// # `Module` Trait
///
/// What every layer has, whatever its inputs and outputs: a name, its
/// parameters and its submodules. Optimizers, `zero_grad` and (later) saving
/// only need this trait.
///
/// Usually derived: `#[derive(Module)]` collects the struct's `Parameter`
/// fields and its `#[module]` fields (see `delta_macros::Module`).
///
/// Running the layer is not part of this trait: layers that take one tensor
/// and return one tensor implement [`Forward`]; layers with other inputs or
/// outputs (an LSTM's state, attention's q/k/v) define their own typed
/// `forward` method instead.
pub trait Module {
    /// The name of the module, e.g. `"Linear"`.
    fn module_name(&self) -> String;

    /// All parameters of the module, including those of its submodules
    /// (recursively), like PyTorch's `Module.parameters()`.
    fn parameters(&self) -> Vec<Parameter>;

    /// The direct submodules of the module.
    fn submodules(&self) -> Vec<&dyn Module> {
        vec![]
    }
}

/// # `Forward` Trait
///
/// A [`Module`] that maps one tensor to one tensor: `Linear`, activations,
/// and anything that can be chained in a sequence (`Box<dyn Forward>`).
pub trait Forward: Module {
    /// Runs the module on `x` (forward propagation).
    fn forward(&self, x: &Tensor) -> Tensor;
}

// ---------------------------------------------------------------------------
// Support for `#[derive(Module)]`
// ---------------------------------------------------------------------------

/// Field types that hold parameters: `Parameter`, and `Option` / `Vec` /
/// arrays of them. Used by `#[derive(Module)]`; not meant to be called
/// directly.
#[doc(hidden)]
pub trait ParameterField {
    fn collect_parameters(&self, out: &mut Vec<Parameter>);
}

impl ParameterField for Parameter {
    fn collect_parameters(&self, out: &mut Vec<Parameter>) {
        out.push(self.clone());
    }
}

impl<T: ParameterField> ParameterField for Option<T> {
    fn collect_parameters(&self, out: &mut Vec<Parameter>) {
        if let Some(p) = self {
            p.collect_parameters(out);
        }
    }
}

impl<T: ParameterField> ParameterField for Vec<T> {
    fn collect_parameters(&self, out: &mut Vec<Parameter>) {
        self.iter().for_each(|p| p.collect_parameters(out));
    }
}

impl<T: ParameterField, const N: usize> ParameterField for [T; N] {
    fn collect_parameters(&self, out: &mut Vec<Parameter>) {
        self.iter().for_each(|p| p.collect_parameters(out));
    }
}

/// Field types that hold submodules: any `Module`, boxed trait objects, and
/// `Option` / `Vec` / arrays of them. Used by `#[derive(Module)]`; not meant
/// to be called directly.
#[doc(hidden)]
pub trait SubmoduleField {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>);
}

impl<M: Module> SubmoduleField for M {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>) {
        out.push(self);
    }
}

impl SubmoduleField for Box<dyn Module> {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>) {
        out.push(self.as_ref());
    }
}

impl SubmoduleField for Box<dyn Forward> {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>) {
        // trait upcasting: `dyn Forward` -> `dyn Module`
        out.push(self.as_ref());
    }
}

impl<T: SubmoduleField> SubmoduleField for Option<T> {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>) {
        if let Some(m) = self {
            m.collect_submodules(out);
        }
    }
}

impl<T: SubmoduleField> SubmoduleField for Vec<T> {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>) {
        self.iter().for_each(|m| m.collect_submodules(out));
    }
}

impl<T: SubmoduleField, const N: usize> SubmoduleField for [T; N] {
    fn collect_submodules<'a>(&'a self, out: &mut Vec<&'a dyn Module>) {
        self.iter().for_each(|m| m.collect_submodules(out));
    }
}
