#[cfg(test)]
mod tests {
    use delta_tensor::randn;

    #[test]
    /// Valid shape of the tensor
    fn valid_shape() {
        delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
        delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[3, 2]);
        delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[1, 6]);
        delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[6, 1]);
    }

    #[test]
    #[should_panic]
    /// Invalid shape of the tensor
    fn invalid_shape() {
        delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[1, 3]);
    }

    #[test]
    fn zeros_like() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
        let a1 = delta_tensor::zeros_like(&a);
        assert_eq!(
            0.,
            a1.to_vec().iter().sum(),
            "zeros_like produces not zeros"
        );
        assert_eq!(
            a.shape(),
            a1.shape(),
            "zeros_like produce wrong shape of a tensor"
        );
        let b = delta_tensor::randn(&[4, 10, 8]);
        let b1 = delta_tensor::zeros_like(&b);
        assert_eq!(
            0.,
            b1.to_vec().iter().sum(),
            "zeros_like produces not zeros"
        );
        assert_eq!(
            b.shape(),
            b1.shape(),
            "zeros_like produce wrong shape of a tensor"
        );
    }

    #[test]
    fn ones_like() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
        let a1 = delta_tensor::ones_like(&a);
        assert_eq!(
            1.,
            a1.to_vec().iter().product(),
            "ones_like produces not ones"
        );
        assert_eq!(
            a.shape(),
            a1.shape(),
            "ones_like produce wrong shape of a tensor"
        );
        let b = delta_tensor::randn(&[4, 10, 8]);
        let b1 = delta_tensor::ones_like(&b);
        assert_eq!(
            1.,
            b1.to_vec().iter().product(),
            "ones_like produces not ones"
        );
        assert_eq!(
            b.shape(),
            b1.shape(),
            "ones_like produce wrong shape of a tensor"
        );
    }

    #[test]
    /// Matrix transpose
    fn t_2d() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
        let t = delta_tensor::tensor(&[0., 3., 1., 4., 2., 5.], &[3, 2]);
        assert_eq!(a.t().shape(), t.shape(), "Shapes are wrong");
        assert_eq!(a.t().to_vec(), t.to_vec(), "Data is wrong");
    }

    #[test]
    /// New tensor of ordered numbers
    fn arange() {
        let a = delta_tensor::arange(0., 6., 1.);
        assert_eq!(a.shape(), vec![a.numel()], "Shape is wrong");
        assert_eq!(a.to_vec(), vec![0., 1., 2., 3., 4., 5.], "Data is wrong");
    }

    #[test]
    /// Reshape the tensor
    fn reshape() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.], &[3, 4]);
        assert_eq!(a.shape(), vec![3, 4]);
        let mut _a = a.reshape(&[1, 12]);
        assert_eq!(_a.shape(), vec![1, 12]);
        _a = a.reshape(&[12, 1]);
        assert_eq!(_a.shape(), vec![12, 1]);
        _a = a.reshape(&[2, 6]);
        assert_eq!(_a.shape(), vec![2, 6]);
        _a = a.reshape(&[1, 3, 4]);
        assert_eq!(_a.shape(), vec![1, 3, 4]);
        _a = a.reshape(&[2, 2, 3]);
        assert_eq!(_a.shape(), vec![2, 2, 3]);
        assert_eq!(a.shape(), vec![3, 4]);

        let a = delta_tensor::arange(0., 9., 1.).view(&[3, 1, 3]);
        assert_eq!(a.stride(), vec![3, 3, 1]);
        assert_eq!(a.shape(), vec![3, 1, 3]);
        let a = a.expand(&[3, 2, 3]);
        assert_eq!(a.stride(), vec![3, 0, 1]);
        assert_eq!(a.shape(), vec![3, 2, 3]);
        let a = a.reshape(&[2, 3, 3]);
        assert_eq!(a.stride(), vec![9, 3, 1]);
        assert_eq!(a.shape(), vec![2, 3, 3]);
        assert_eq!(
            a.storage(),
            vec![
                0., 1., 2., 0., 1., 2., 3., 4., 5., 3., 4., 5., 6., 7., 8., 6., 7., 8.0
            ]
        );
    }

    #[test]
    #[should_panic]
    /// Invalid view of the tensor
    fn reshape_invalid() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.], &[3, 4]);
        a.reshape(&[4, 5]);
    }

    #[test]
    /// View the tensor
    fn view() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.], &[3, 4]);
        let b = a.view(&[1, 12]);
        assert_eq!(b.shape(), vec![1, 12]);
        let c = a.view(&[12, 1]);
        assert_eq!(c.shape(), vec![12, 1]);
        let d = a.view(&[2, 6]);
        assert_eq!(d.shape(), vec![2, 6]);
        let e = a.view(&[1, 3, 4]);
        assert_eq!(e.shape(), vec![1, 3, 4]);
        let f = a.view(&[2, 2, 3]);
        assert_eq!(f.shape(), vec![2, 2, 3]);
    }

    #[test]
    #[should_panic]
    /// Invalid view of the tensor
    fn view_invalid() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.], &[3, 4]);
        a.view(&[4, 5]);
    }

    #[test]
    #[should_panic]
    fn view_invalid_2() {
        let a = delta_tensor::arange(0., 9., 1.).view(&[3, 1, 3]);
        let a = a.expand(&[3, 2, 3]);
        a.view(&[2, 3, 3]);
    }

    #[test]
    fn pow() {
        let a = delta_tensor::tensor(&[0., 1., 2., 3., 4., 5.], &[2, 3]);
        let b = delta_tensor::tensor(&[0., 1., 4., 9., 16., 25.], &[2, 3]);
        assert_eq!(a.pow(2.).to_vec(), b.to_vec(), "Pow is wrong");
    }

    #[test]
    fn pow_fractional_and_negative_base() {
        let a = delta_tensor::tensor(&[4., 8., -2.], &[3]);
        assert_close(&a.clone().pow(1.5).to_vec()[..2], &[8., 8f64.powf(1.5)]);
        // an integer-valued exponent works on a negative base...
        assert_eq!(a.clone().pow(3.).to_vec()[2], -8.);
        // ...a fractional one gives NaN there, like f64::powf
        assert!(a.pow(0.5).to_vec()[2].is_nan());
    }

    #[test]
    fn sqrt() {
        let a = delta_tensor::tensor(&[0., 1., 4., 2.25], &[2, 2]);
        let want = [0., 1., 2., 1.5];
        assert_eq!(a.clone().sqrt().to_vec(), want);
        assert_eq!(delta_tensor::sqrt(&a).to_vec(), want);
        assert_eq!(a.sqrt().shape(), vec![2, 2]);
    }

    #[test]
    fn neg() {
        let a = delta_tensor::arange(0., 10., 1.0);
        let b = -a.clone();
        assert_eq!(b.to_vec(), delta_tensor::arange(0., -10., -1.0).to_vec());
    }

    #[test]
    fn randn_macro() {
        let a = randn![2, 3];
        let b = delta_tensor::randn(&[2, 3]);
        assert_eq!(a.numel(), b.numel());
        assert_eq!(a.shape(), b.shape());
    }

    #[test]
    fn randn_macro_trailing_comma() {
        let a = randn![2, 3,];
        assert_eq!(a.shape(), vec![2, 3]);
        assert!(a.to_vec().iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn tensor_macro_infers_shape() {
        let a = delta_tensor::tensor!([[1., 2., 3.], [4., 5., 6.]]);
        assert_eq!(a.shape(), vec![2, 3]);
        assert_eq!(a.to_vec(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn stride() {
        let a = delta_tensor::ones(&[1, 1, 3, 1, 3, 3]);
        assert_eq!(a.stride(), vec![27, 27, 9, 9, 3, 1]);

        let a = a.expand(&[2, 2, 3, 3, 3, 3]);
        assert_eq!(a.stride(), vec![0, 0, 9, 0, 3, 1]);

        let a = delta_tensor::ones(&[4, 1]);
        assert_eq!(a.stride(), vec![1, 1]);

        let a = a.expand(&[4, 5]);
        assert_eq!(a.stride(), vec![1, 0]);

        let a = delta_tensor::ones(&[4, 1, 1]);
        assert_eq!(a.stride(), vec![1, 1, 1]);

        let a = a.expand(&[4, 3, 5]);
        assert_eq!(a.stride(), vec![1, 0, 0]);
    }

    #[test]
    fn storage() {
        let a = delta_tensor::ones(&[2, 3, 4]);
        let b: Vec<f64> = vec![1.0; 2 * 3 * 4];
        assert_eq!(a.storage(), b);
    }

    #[test]
    fn expand() {
        let a = delta_tensor::ones(&[1, 1, 3, 1, 3, 3]);
        let b = a.expand(&[2, 2, 3, 3, 3, 3]);
        assert_eq!(a.shape(), vec![1, 1, 3, 1, 3, 3]);
        assert_eq!(b.shape(), vec![2, 2, 3, 3, 3, 3]);
        assert_eq!(a.stride(), vec![27, 27, 9, 9, 3, 1]);
        assert_eq!(b.stride(), vec![0, 0, 9, 0, 3, 1]);
    }

    #[test]
    fn unsqueeze() {
        let a = randn!(2, 3, 4);
        let b = a.unsqueeze(1);
        assert_eq!(a.shape(), vec![2, 3, 4]);
        assert_eq!(b.stride(), vec![12, 4, 4, 1]);
        assert_eq!(b.shape(), vec![2, 1, 3, 4]);
        let c = b.unsqueeze(4);
        assert_eq!(a.shape(), vec![2, 3, 4]);
        assert_eq!(b.shape(), vec![2, 1, 3, 4]);
        assert_eq!(c.shape(), vec![2, 1, 3, 4, 1]);
        let d = a.unsqueeze(0);
        assert_eq!(d.shape(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn squeeze() {
        let a = randn!(2, 1, 3, 4, 1);
        let b = a.squeeze(&[]);
        assert_eq!(a.shape(), vec![2, 1, 3, 4, 1]);
        assert_eq!(b.shape(), vec![2, 3, 4]);
        let c = a.squeeze(&[1, 2]);
        assert_eq!(a.shape(), vec![2, 1, 3, 4, 1]);
        assert_eq!(b.shape(), vec![2, 3, 4]);
        assert_eq!(c.shape(), vec![2, 3, 4, 1]);
    }

    #[test]
    fn eye() {
        let expectation = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let actual = delta_tensor::eye(4).to_vec();
        assert_eq!(actual, expectation);
    }

    #[test]
    fn cat() {
        let exp = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let a = delta_tensor::ones(&[2, 4]);
        let b = delta_tensor::zeros(&[1, 4]);
        let c = delta_tensor::cat(&[a, b], 0);
        assert_eq!(c.to_vec(), exp);

        let exp = vec![1., 1., 1., 1., 0., 0., 0., 0.];
        let a = delta_tensor::ones(&[1, 4]);
        let b = delta_tensor::zeros(&[1, 4]);
        let c = delta_tensor::cat(&[a, b], -1);
        assert_eq!(c.to_vec(), exp);
    }

    #[test]
    fn sum() {
        let a = delta_tensor::ones(&[1, 4]).sum(Some(1), false);
        let a_e = vec![4.];
        assert_eq!(a.to_vec(), a_e);
        let b = delta_tensor::ones(&[4, 4]).sum(Some(0), false);
        let b_e = vec![4., 4., 4., 4.];
        assert_eq!(b.to_vec(), b_e);
    }

    #[test]
    fn mean() {
        let a = delta_tensor::arange(0., 9., 1.).reshape(&[3, 3]);
        let a0 = a.reshape(&[9]).mean(Some(0), false);
        let a0_e = vec![4.];
        assert_eq!(a0.to_vec(), a0_e);
        let a1 = a.mean(Some(0), false);
        let a1_e = vec![3., 4., 5.];
        assert_eq!(a1.to_vec(), a1_e);
        let a2 = a.mean(Some(1), false);
        let a2_e = vec![1., 4., 7.];
        assert_eq!(a2.to_vec(), a2_e);
    }

    // ---- min / max ----
    //
    // a = [[3, -1, 4],
    //      [1,  5, -9]]
    fn min_max_input() -> delta_tensor::Tensor {
        delta_tensor::tensor(&[3., -1., 4., 1., 5., -9.], &[2, 3])
    }

    /// x[0] = [[5, 2], [7, 1]], x[1] = [[3, 8], [4, 6]]
    fn min_max_input_3d() -> delta_tensor::Tensor {
        delta_tensor::tensor(&[5., 2., 7., 1., 3., 8., 4., 6.], &[2, 2, 2])
    }

    #[test]
    fn min() {
        let a = min_max_input();
        // whole tensor: a 0-D result, like torch.min(a)
        let m = a.min(None, false);
        assert_eq!(m.shape(), Vec::<usize>::new());
        assert_eq!(m.item(), -9.);
        assert_eq!(a.min(Some(0), false).to_vec(), vec![1., -1., -9.]);
        assert_eq!(a.min(Some(1), false).to_vec(), vec![-1., -9.]);
        assert_eq!(a.min(Some(-1), false).to_vec(), vec![-1., -9.]);
    }

    #[test]
    fn max() {
        let a = min_max_input();
        let m = a.max(None, false);
        assert_eq!(m.shape(), Vec::<usize>::new());
        assert_eq!(m.item(), 5.);
        assert_eq!(a.max(Some(0), false).to_vec(), vec![3., 5., 4.]);
        assert_eq!(a.max(Some(1), false).to_vec(), vec![4., 5.]);
        assert_eq!(a.max(Some(-1), false).to_vec(), vec![4., 5.]);
    }

    #[test]
    fn min_max_keepdim_shapes() {
        let a = min_max_input();
        assert_eq!(a.max(Some(0), false).shape(), vec![3]);
        assert_eq!(a.max(Some(0), true).shape(), vec![1, 3]);
        assert_eq!(a.min(Some(1), true).shape(), vec![2, 1]);
        assert_eq!(a.min(Some(1), true).to_vec(), vec![-1., -9.]);
        // all dims with keepdim: every dim becomes 1, like `sum(None, true)`
        assert_eq!(a.max(None, true).shape(), vec![1, 1]);
        assert_eq!(a.max(None, true).to_vec(), vec![5.]);
        // reducing the only dim of a 1-D tensor gives a 0-D one
        let v = delta_tensor::tensor(&[2., 7., 1.], &[3]);
        assert_eq!(v.max(Some(0), false).shape(), Vec::<usize>::new());
        assert_eq!(v.max(Some(0), false).item(), 7.);
    }

    #[test]
    fn min_max_middle_dim_of_3d() {
        // outer and inner are both > 1 here: catches wrong output sizes/indexing
        let x = min_max_input_3d();
        assert_eq!(x.max(Some(1), false).to_vec(), vec![7., 2., 4., 8.]);
        assert_eq!(x.min(Some(1), false).to_vec(), vec![5., 1., 3., 6.]);
        assert_eq!(x.max(Some(0), false).to_vec(), vec![5., 8., 7., 6.]);
        assert_eq!(x.max(Some(-1), false).to_vec(), vec![5., 7., 8., 6.]);
        assert_eq!(x.min(Some(2), true).shape(), vec![2, 2, 1]);
    }

    #[test]
    fn min_max_of_a_view() {
        // a.t() = [[3, 1], [-1, 5], [4, -9]]
        let t = min_max_input().t();
        assert_eq!(t.max(Some(1), false).to_vec(), vec![3., 5., 4.]);
        assert_eq!(t.min(Some(0), false).to_vec(), vec![-1., -9.]);
    }

    #[test]
    fn max_propagates_nan() {
        // like PyTorch: any NaN in the reduced elements gives NaN
        let x = delta_tensor::tensor(&[1., f64::NAN, 3., 4., 5., 6.], &[2, 3]);
        assert!(x.max(None, false).item().is_nan());
        assert!(x.min(None, false).item().is_nan());
        let rows = x.max(Some(1), false).to_vec();
        assert!(rows[0].is_nan());
        assert_eq!(rows[1], 6.);
    }

    #[test]
    #[should_panic]
    fn max_of_empty_tensor_panics() {
        // PyTorch raises an error: there is no maximum of nothing
        delta_tensor::tensor(&[], &[0]).max(None, false);
    }

    #[test]
    fn max_backward_goes_to_the_maximum() {
        let x = delta_tensor::tensor(&[1., 3., 2.], &[3]);
        x.max(None, false).backward();
        assert_eq!(grad_of(&x), Some(vec![0., 1., 0.]));

        let x = delta_tensor::tensor(&[1., 3., 2.], &[3]);
        x.min(None, false).backward();
        assert_eq!(grad_of(&x), Some(vec![1., 0., 0.]));
    }

    #[test]
    fn max_backward_splits_ties_evenly() {
        // whole-tensor max/min: equal extremes share the gradient, like PyTorch
        let x = delta_tensor::tensor(&[3., 1., 3.], &[3]);
        x.max(None, false).backward();
        assert_eq!(grad_of(&x), Some(vec![0.5, 0., 0.5]));
    }

    #[test]
    fn max_min_backward_along_dim() {
        // one selected element per reduced slice
        let a = min_max_input();
        a.max(Some(1), false).sum(None, false).backward();
        assert_eq!(grad_of(&a), Some(vec![0., 0., 1., 0., 1., 0.]));

        let a = min_max_input();
        a.min(Some(0), false).sum(None, false).backward();
        assert_eq!(grad_of(&a), Some(vec![0., 1., 0., 1., 0., 1.]));
    }

    #[test]
    fn max_backward_uses_the_incoming_gradient() {
        // d/da sum(max(a, dim=1) * [2, 3]): 2 and 3 land on each row's maximum
        let a = min_max_input();
        let w = delta_tensor::tensor(&[2., 3.], &[2]);
        (a.max(Some(1), false) * w).sum(None, false).backward();
        assert_eq!(grad_of(&a), Some(vec![0., 0., 2., 0., 3., 0.]));
    }

    // ---- 0-D (scalar) tensors ----

    #[test]
    fn scalar_tensor() {
        let s = delta_tensor::tensor(&[3.], &[]);
        assert_eq!(s.shape(), Vec::<usize>::new());
        assert_eq!(s.numel(), 1);
        assert_eq!(s.item(), 3.);
        assert_eq!(format!("{s}"), "tensor(3., requires_grad=True)");
    }

    #[test]
    fn scalar_broadcast_backward() {
        let s = delta_tensor::tensor(&[3.], &[]);
        let v = delta_tensor::tensor(&[1., 2.], &[2]);
        let y = s.clone() + v.clone();
        assert_eq!(y.shape(), vec![2]);
        assert_eq!(y.to_vec(), vec![4., 5.]);
        let z: delta_tensor::Tensor = y * 2.0_f64;
        z.sum(None, false).backward();
        // s is broadcast to both elements: its gradient is summed back
        assert_eq!(s.grad().map(|g| g.to_vec()), Some(vec![4.]));
        assert_eq!(v.grad().map(|g| g.to_vec()), Some(vec![2., 2.]));
    }

    #[test]
    fn scalar_backward() {
        let w = delta_tensor::tensor(&[5.], &[]);
        (w.clone() * w.clone()).backward();
        assert_eq!(w.grad().map(|g| g.to_vec()), Some(vec![10.]));
    }

    #[test]
    fn reduce_1d_to_scalar() {
        let a = delta_tensor::tensor(&[1., 2., 3.], &[3]);
        assert_eq!(a.sum(Some(0), false).shape(), Vec::<usize>::new());
        assert_eq!(a.mean(Some(0), false).item(), 2.);
        assert_eq!(a.sum(Some(0), true).shape(), vec![1]);
    }

    #[test]
    #[should_panic(expected = "cannot be converted to a scalar")]
    fn item_needs_one_element() {
        delta_tensor::tensor(&[1., 2.], &[2]).item();
    }

    // ── gradients as tensors ─────────────────────────────────────────────

    /// The gradient as a `Vec`, or `None` if there is none.
    fn grad_of(t: &delta_tensor::Tensor) -> Option<Vec<f64>> {
        t.grad().map(|g| g.to_vec())
    }

    #[test]
    fn grad_accumulates_over_backward_calls() {
        let x = delta_tensor::tensor(&[1., 2.], &[2]);
        (x.clone() * x.clone()).sum(None, false).backward();
        assert_eq!(grad_of(&x), Some(vec![2., 4.]));
        // no zero_grad in between: the second backward adds to the first
        (x.clone() * x.clone()).sum(None, false).backward();
        assert_eq!(grad_of(&x), Some(vec![4., 8.]));
    }

    #[test]
    fn stored_grad_is_never_modified_in_place() {
        // `a + a` sends the same gradient to both sides of Add
        let a = delta_tensor::tensor(&[1., 2.], &[2]);
        (a.clone() + a.clone()).sum(None, false).backward();
        let first = a.grad().unwrap();
        assert_eq!(first.to_vec(), vec![2., 2.]);
        // a later backward replaces the gradient, the old tensor keeps its values
        (a.clone() + a.clone()).sum(None, false).backward();
        assert_eq!(grad_of(&a), Some(vec![4., 4.]));
        assert_eq!(first.to_vec(), vec![2., 2.]);
    }

    #[test]
    fn input_without_requires_grad_gets_no_grad() {
        let w = delta_tensor::tensor(&[1., 2.], &[2]);
        let x = delta_tensor::tensor(&[3., 4.], &[2]).requires_grad(false);
        // used to panic: backward tried to add to `x`'s missing gradient
        (w.clone() * x.clone()).sum(None, false).backward();
        assert_eq!(grad_of(&w), Some(vec![3., 4.]));
        assert!(x.grad().is_none());
    }

    #[test]
    fn op_without_grad_inputs_records_no_graph() {
        let a = delta_tensor::tensor(&[1., 2.], &[2]).requires_grad(false);
        let b = delta_tensor::tensor(&[3., 4.], &[2]).requires_grad(false);
        let c = a * b;
        assert!(!c.is_requires_grad());
        assert_eq!(c.to_vec(), vec![3., 8.]);
    }

    #[test]
    #[should_panic(expected = "does not require grad")]
    fn backward_needs_requires_grad() {
        let a = delta_tensor::tensor(&[1., 2.], &[2]).requires_grad(false);
        a.sum(None, false).backward();
    }

    #[test]
    fn requires_grad_false_drops_the_grad() {
        let x = delta_tensor::tensor(&[1., 2.], &[2]);
        x.sum(None, false).backward();
        assert!(x.grad().is_some());
        let x = x.requires_grad(false);
        assert!(!x.is_requires_grad());
        assert!(x.grad().is_none());
    }

    #[test]
    fn views_copy_requires_grad() {
        let x = delta_tensor::tensor(&[1., 2., 3., 4.], &[2, 2]);
        assert!(x.t().is_requires_grad());
        assert!(x.reshape(&[4]).is_requires_grad());
        let y = delta_tensor::tensor(&[1., 2., 3., 4.], &[2, 2]).requires_grad(false);
        assert!(!y.t().is_requires_grad());
        assert!(!y.unsqueeze(0).is_requires_grad());
    }

    #[test]
    fn zero_grad_set_to_none_or_zeros() {
        let x = delta_tensor::tensor(&[1., 2.], &[2]);
        // no gradient yet: zeroing keeps `None`, it creates nothing
        x.zero_grad(false);
        assert!(x.grad().is_none());

        x.sum(None, false).backward();
        x.zero_grad(false);
        assert_eq!(grad_of(&x), Some(vec![0., 0.]));

        x.zero_grad(true);
        assert!(x.grad().is_none());
    }

    #[test]
    fn grad_is_a_plain_leaf() {
        let x = delta_tensor::tensor(&[1., 2.], &[2]);
        (x.clone() * x.clone()).sum(None, false).backward();
        let g = x.grad().unwrap();
        assert_eq!(g.shape(), vec![2]);
        assert!(!g.is_requires_grad());
        assert!(g.grad().is_none());
    }

    // ── log ──────────────────────────────────────────────────────────────

    fn assert_close(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "length: {got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn log_values() {
        let e = std::f64::consts::E;
        let x = delta_tensor::tensor(&[1., e, e * e], &[3]);
        assert_close(&x.log().to_vec(), &[0., 1., 2.]);
    }

    #[test]
    fn log2_and_log10_are_exact_on_powers() {
        // exact, like f64::log2/log10 and PyTorch; `x.log(10.0)` would give
        // log10(1000) = 2.9999999999999996
        let x = delta_tensor::tensor(&[1., 2., 8., 1024.], &[4]);
        assert_eq!(x.log2().to_vec(), vec![0., 1., 3., 10.]);
        let x = delta_tensor::tensor(&[1., 10., 1000., 1e6], &[4]);
        assert_eq!(x.log10().to_vec(), vec![0., 1., 3., 6.]);
    }

    // ── trig ─────────────────────────────────────────────────────────────
    // `assert_close` (above): libm results can differ in the last bits
    // between platforms, so trig values are not compared exactly.

    #[test]
    fn trig() {
        use std::f64::consts::PI;
        let x = delta_tensor::tensor(&[0., -2., 8., PI], &[4]);
        let want_sin = [0f64, -2., 8., PI].map(f64::sin);
        let want_cos = [0f64, -2., 8., PI].map(f64::cos);
        let want_tan = [0f64, -2., 8., PI].map(f64::tan);
        assert_close(&x.sin().to_vec(), &want_sin);
        assert_close(&x.cos().to_vec(), &want_cos);
        assert_close(&x.tan().to_vec(), &want_tan);
        // a few known values
        assert_close(&x.sin().to_vec()[..1], &[0.]);
        assert_close(&x.cos().to_vec()[3..], &[-1.]);
        // the free functions give the same values as the methods
        assert_eq!(delta_tensor::sin(&x).to_vec(), x.sin().to_vec());
        assert_eq!(delta_tensor::cos(&x).to_vec(), x.cos().to_vec());
        assert_eq!(delta_tensor::tan(&x).to_vec(), x.tan().to_vec());
    }

    #[test]
    fn trig_keeps_shape() {
        let x = delta_tensor::tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        assert_eq!(x.sin().shape(), vec![2, 3]);
        assert_eq!(x.t().cos().shape(), vec![3, 2]);
        // a transposed input is read in logical order
        assert_eq!(x.t().tan().to_vec(), x.tan().t().to_vec());
    }

    #[test]
    fn sign() {
        let x = delta_tensor::tensor(&[-1., 10., -1000., 1e6, 0., -0., -1e-300], &[7]);
        // sign(0) = 0 for both zeros, as in PyTorch (f64::signum gives ±1)
        assert_eq!(x.sign().to_vec(), vec![-1., 1., -1., 1., 0., 0., -1.]);
        assert_eq!(delta_tensor::sign(&x).to_vec(), x.sign().to_vec());
    }

    #[test]
    fn sign_keeps_nan() {
        let x = delta_tensor::tensor(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY], &[3]);
        let s = x.sign().to_vec();
        assert!(s[0].is_nan());
        assert_eq!(&s[1..], &[1., -1.]);
    }

    #[test]
    fn deg2rad_rad2deg() {
        use std::f64::consts::PI;
        let deg = delta_tensor::tensor(&[0., 90., 180., -360.], &[4]);
        assert_close(
            &delta_tensor::deg2rad(&deg).to_vec(),
            &[0., PI / 2., PI, -2. * PI],
        );
        // round trip
        assert_close(
            &delta_tensor::rad2deg(&delta_tensor::deg2rad(&deg)).to_vec(),
            &deg.to_vec(),
        );
    }

    #[test]
    fn log_keeps_shape() {
        let x = delta_tensor::tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        assert_eq!(x.log().shape(), vec![2, 3]);
        let s = delta_tensor::tensor(&[1.], &[]);
        assert_eq!(s.log().shape(), Vec::<usize>::new());
        assert_eq!(s.log().item(), 0.);
    }

    #[test]
    fn log_of_non_positive_is_inf_or_nan() {
        // no panic, like PyTorch: log(0) = -inf, log(x < 0) = NaN
        let y = delta_tensor::tensor(&[0., -1.], &[2]).log().to_vec();
        assert_eq!(y[0], f64::NEG_INFINITY);
        assert!(y[1].is_nan());
    }

    #[test]
    fn log_does_not_modify_its_input() {
        let x = delta_tensor::tensor(&[1., 2., 4.], &[3]);
        x.log().sum(None, false).backward();
        assert_eq!(x.to_vec(), vec![1., 2., 4.]);
        assert!(x.is_requires_grad());
    }

    #[test]
    fn log_backward() {
        // d ln(x)/dx = 1/x, d log2(x)/dx = 1/(x ln 2), d log10(x)/dx = 1/(x ln 10)
        let data = [1., 2., 4.];
        let (ln2, ln10) = (2f64.ln(), 10f64.ln());

        let x = delta_tensor::tensor(&data, &[3]);
        x.log().sum(None, false).backward();
        assert_close(&grad_of(&x).unwrap(), &[1., 0.5, 0.25]);

        let x = delta_tensor::tensor(&data, &[3]);
        x.log2().sum(None, false).backward();
        assert_close(&grad_of(&x).unwrap(), &data.map(|v| 1. / (v * ln2)));

        let x = delta_tensor::tensor(&data, &[3]);
        x.log10().sum(None, false).backward();
        assert_close(&grad_of(&x).unwrap(), &data.map(|v| 1. / (v * ln10)));
    }

    #[test]
    fn log_backward_adds_to_other_gradients() {
        // d(ln(x) + x)/dx = 1/x + 1: `x` is also used outside the log
        let x = delta_tensor::tensor(&[1., 2., 4.], &[3]);
        (x.log() + x.clone()).sum(None, false).backward();
        assert_close(&grad_of(&x).unwrap(), &[2., 1.5, 1.25]);
    }

    // ── negative dims ────────────────────────────────────────────────────

    #[test]
    fn normalize_dim_counts_from_the_end() {
        use delta_tensor::normalize_dim;
        assert_eq!(normalize_dim(0, 3), 0);
        assert_eq!(normalize_dim(2, 3), 2);
        assert_eq!(normalize_dim(-1, 3), 2);
        assert_eq!(normalize_dim(-3, 3), 0);
    }

    #[test]
    #[should_panic(expected = "dim 3 out of range for a 3-D tensor")]
    fn normalize_dim_rejects_too_large() {
        delta_tensor::normalize_dim(3, 3);
    }

    #[test]
    #[should_panic(expected = "dim -4 out of range for a 3-D tensor")]
    fn normalize_dim_rejects_too_negative() {
        delta_tensor::normalize_dim(-4, 3);
    }

    #[test]
    fn sum_and_mean_negative_dim() {
        let x = delta_tensor::tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        // -1 is the last dim, -2 the first
        assert_eq!(
            x.sum(Some(-1), false).to_vec(),
            x.sum(Some(1), false).to_vec()
        );
        assert_eq!(x.sum(Some(-1), false).to_vec(), vec![6., 15.]);
        assert_eq!(x.sum(Some(-2), false).to_vec(), vec![5., 7., 9.]);
        assert_eq!(x.sum(Some(-1), true).shape(), vec![2, 1]);
        assert_eq!(x.mean(Some(-1), false).to_vec(), vec![2., 5.]);
        assert_eq!(x.mean(Some(-2), true).shape(), vec![1, 3]);
        assert_eq!(x.mean(Some(-2), true).to_vec(), vec![2.5, 3.5, 4.5]);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn sum_rejects_dim_out_of_range() {
        let x = delta_tensor::tensor(&[1., 2., 3., 4.], &[2, 2]);
        x.sum(Some(-3), false);
    }

    #[test]
    fn cat_negative_dim() {
        let a = delta_tensor::tensor(&[1., 2., 3., 4.], &[2, 2]);
        let b = delta_tensor::tensor(&[5., 6., 7., 8.], &[2, 2]);
        let last = delta_tensor::cat(&[a.clone(), b.clone()], -1);
        assert_eq!(last.shape(), vec![2, 4]);
        assert_eq!(
            last.to_vec(),
            delta_tensor::cat(&[a.clone(), b.clone()], 1).to_vec()
        );
        assert_eq!(delta_tensor::cat(&[a, b], -2).shape(), vec![4, 2]);
    }
}
