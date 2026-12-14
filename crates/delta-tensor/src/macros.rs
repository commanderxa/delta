//! Declarative macros: `tensor!` and `randn!`, plus their hidden helpers.
//!
//! `#[macro_export]` puts every macro here at the crate root
//! (`delta_tensor::tensor!`), whatever module defines it. Inside the macros,
//! `$crate` refers to this crate, so they work from any crate that uses them.

#[macro_export]
#[doc(hidden)]
macro_rules! __tensor_shape {
    ( [ $( $elem:tt ),* $(,)? ] ) => {{
        let mut shape = vec![0usize];
        $(
            let child = $crate::__tensor_shape!($elem);
            if shape.len() == 1 {
                shape.extend_from_slice(&child);
            } else {
                assert_eq!(
                    &shape[1..],
                    child.as_slice(),
                    "tensor! rows must have consistent inner shapes"
                );
            }
            shape[0] += 1;
        )*
        shape
    }};
    ( & [ $( $elem:tt ),* $(,)? ] ) => {
        $crate::__tensor_shape!([ $( $elem ),* ])
    };
    ( $scalar:expr ) => {
        Vec::<usize>::new()
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! __tensor_flatten {
    ( $out:ident ; [ $( $elem:tt ),* $(,)? ] ) => {{
        $(
            $crate::__tensor_flatten!($out ; $elem);
        )*
    }};
    ( $out:ident ; & [ $( $elem:tt ),* $(,)? ] ) => {{
        $(
            $crate::__tensor_flatten!($out ; $elem);
        )*
    }};
    ( $out:ident ; $scalar:expr ) => {{
        $out.push(($scalar) as f64);
    }};
}

/// A tensor from nested array literals; the shape is inferred from the
/// nesting: `tensor!([[1., 2.], [3., 4.]])` has shape `[2, 2]`.
///
/// Panics if rows have different lengths.
#[macro_export]
macro_rules! tensor {
    ($data:tt) => {{
        let shape = $crate::__tensor_shape!($data);
        let mut flat = Vec::new();
        $crate::__tensor_flatten!(flat; $data);
        $crate::tensor(&flat, &shape)
    }};
}

/// A tensor of the given shape with random values in [0, 1), like
/// `randn(&[..])`: `randn![2, 3]`. A trailing comma is allowed.
#[macro_export]
macro_rules! randn {
    ($($element:expr),+ $(,)?) => {
        $crate::randn(&[$($element),+])
    };
}
