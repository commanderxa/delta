//! Procedural macros for `delta`.
//!
//! A `proc-macro = true` crate can export only procedural macros, so this
//! crate holds only `#[derive(Module)]`. Users get it through `delta-nn`
//! (`use delta_nn::Module;` brings in both the trait and the derive).

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::quote;
use syn::{
    Data, DeriveInput, Fields, GenericArgument, Ident, Member, PathArguments, Type,
    parse_macro_input,
};

/// Derives the `Module` trait: `module_name`, `parameters` and `submodules`.
///
/// - Fields whose type holds `Parameter`s are parameters, found by their
///   type: `Parameter`, `Option<Parameter>`, `Vec<Parameter>`,
///   `[Parameter; N]` (and nestings of those).
/// - Fields marked `#[module]` are submodules: any type implementing
///   `Module`, `Box<dyn Module>`, `Box<dyn Forward>`, and `Option` / `Vec` /
///   arrays of those.
/// - Other fields (sizes, flags, ...) are ignored.
///
/// `parameters()` returns the struct's own parameters followed by those of
/// every submodule, recursively, as PyTorch's `Module.parameters()` does.
/// `module_name()` is the struct's name.
///
/// Running the module is not derived: implement `Forward` for
/// tensor-in/tensor-out layers, or write a typed `forward` method.
///
/// # Example
///
/// ```ignore
/// use delta_nn::{Forward, Linear, Module, Parameter};
///
/// #[derive(Module)]
/// struct Mlp {
///     #[module]
///     hidden: Linear,
///     #[module]
///     out: Linear,
///     scale: Parameter,
///     dropout: f64, // ignored
/// }
///
/// impl Forward for Mlp {
///     fn forward(&self, x: &Tensor) -> Tensor {
///         self.out.forward(&self.hidden.forward(x)) * self.scale.0.clone()
///     }
/// }
/// ```
#[proc_macro_derive(Module, attributes(module))]
pub fn derive_module(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(&input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand(input: &DeriveInput) -> syn::Result<TokenStream2> {
    let name = &input.ident;
    let name_str = name.to_string();

    let fields = match &input.data {
        Data::Struct(data) => &data.fields,
        _ => {
            return Err(syn::Error::new_spanned(
                name,
                "#[derive(Module)] works only on structs",
            ));
        }
    };

    let mut parameters: Vec<Member> = Vec::new();
    let mut submodules: Vec<Member> = Vec::new();
    let members: Vec<(Member, &syn::Field)> = match fields {
        Fields::Named(f) => f
            .named
            .iter()
            .map(|field| (Member::Named(field.ident.clone().unwrap()), field))
            .collect(),
        Fields::Unnamed(f) => f
            .unnamed
            .iter()
            .enumerate()
            .map(|(i, field)| (Member::from(i), field))
            .collect(),
        Fields::Unit => Vec::new(),
    };
    for (member, field) in members {
        let is_module = field.attrs.iter().any(|a| a.path().is_ident("module"));
        if is_module {
            submodules.push(member);
        } else if holds_parameter(&field.ty) {
            parameters.push(member);
        }
    }

    let nn = nn_path();
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    Ok(quote! {
        impl #impl_generics #nn::Module for #name #ty_generics #where_clause {
            fn module_name(&self) -> ::std::string::String {
                ::std::string::String::from(#name_str)
            }

            fn parameters(&self) -> ::std::vec::Vec<#nn::Parameter> {
                let mut out = ::std::vec::Vec::new();
                #(
                    #nn::module::ParameterField::collect_parameters(&self.#parameters, &mut out);
                )*
                for m in #nn::Module::submodules(self) {
                    out.extend(m.parameters());
                }
                out
            }

            fn submodules(&self) -> ::std::vec::Vec<&dyn #nn::Module> {
                let mut out: ::std::vec::Vec<&dyn #nn::Module> = ::std::vec::Vec::new();
                #(
                    #nn::module::SubmoduleField::collect_submodules(&self.#submodules, &mut out);
                )*
                out
            }
        }
    })
}

/// `true` if the type is `Parameter`, or contains it as a generic argument
/// or array element (`Option<Parameter>`, `Vec<Parameter>`, `[Parameter; 2]`).
fn holds_parameter(ty: &Type) -> bool {
    match ty {
        Type::Path(tp) => tp.path.segments.iter().any(|seg| {
            seg.ident == "Parameter"
                || match &seg.arguments {
                    PathArguments::AngleBracketed(args) => args.args.iter().any(|arg| match arg {
                        GenericArgument::Type(t) => holds_parameter(t),
                        _ => false,
                    }),
                    _ => false,
                }
        }),
        Type::Array(a) => holds_parameter(&a.elem),
        Type::Group(g) => holds_parameter(&g.elem),
        Type::Paren(p) => holds_parameter(&p.elem),
        _ => false,
    }
}

/// The path to `delta-nn` as seen from the crate using the derive:
/// `::delta_nn` if it depends on `delta-nn` (or is `delta-nn`, which declares
/// `extern crate self as delta_nn`), otherwise `::delta::nn` through the
/// `delta` facade. Renamed dependencies are followed.
fn nn_path() -> TokenStream2 {
    let ident = |name: &str| Ident::new(name, Span::call_site());
    match crate_name("delta-nn") {
        Ok(FoundCrate::Itself) => quote!(::delta_nn),
        Ok(FoundCrate::Name(n)) => {
            let n = ident(&n);
            quote!(::#n)
        }
        Err(_) => match crate_name("delta") {
            Ok(FoundCrate::Name(n)) => {
                let n = ident(&n);
                quote!(::#n::nn)
            }
            _ => quote!(::delta_nn),
        },
    }
}
