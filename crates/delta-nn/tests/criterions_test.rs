//! `CrossEntropyLoss` tests. Expected values follow PyTorch's
//! `nn.CrossEntropyLoss` and were computed independently (log-softmax by hand).
//!
//! `measure(input, target)`, as in PyTorch: `input` holds the logits of shape `[N, C]`
//! (or `[C]` for a single sample). The target is either
//! - class indices of shape `[N]` (stored as `f64`: `2.0` means class 2), or
//! - class probabilities of the same shape as the logits (one-hot or soft).

#[cfg(test)]
mod tests {
    use delta_nn::criterions::{CrossEntropyLoss, Reduction};
    use delta_tensor::{Tensor, tensor};

    /// Logits for N = 2 samples and C = 3 classes.
    fn logits() -> Tensor {
        tensor(&[1., 2., 3., 1., 0., -1.], &[2, 3])
    }

    /// Class indices: sample 0 is class 2, sample 1 is class 1.
    fn classes() -> Tensor {
        tensor(&[2., 1.], &[2])
    }

    /// The same targets as one-hot probabilities.
    fn one_hot() -> Tensor {
        tensor(&[0., 0., 1., 0., 1., 0.], &[2, 3])
    }

    /// Per-class weights, shape `[C]`.
    fn weight() -> Tensor {
        tensor(&[0.2, 0.3, 0.5], &[3])
    }

    fn ce(reduction: Option<Reduction>) -> CrossEntropyLoss {
        CrossEntropyLoss::new(reduction, None)
    }

    fn assert_close(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "length: {got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-9, "got {got:?}, want {want:?}");
        }
    }

    // ── values ───────────────────────────────────────────────────────────

    #[test]
    fn no_reduction_gives_one_loss_per_sample() {
        // l_n = -log softmax(x_n)[y_n]
        let l = ce(None).measure(logits(), classes());
        assert_eq!(l.shape(), vec![2]);
        assert_close(&l.to_vec(), &[0.4076059644443806, 1.4076059644443804]);
    }

    #[test]
    fn mean_is_the_default_reduction() {
        let l = CrossEntropyLoss::default().measure(logits(), classes());
        assert_eq!(l.numel(), 1);
        assert_close(&[l.item()], &[0.9076059644443805]);
    }

    #[test]
    fn sum_reduction() {
        let l = ce(Some(Reduction::SUM)).measure(logits(), classes());
        assert_close(&[l.item()], &[1.815211928888761]);
    }

    #[test]
    fn one_hot_target_equals_class_indices() {
        for r in [None, Some(Reduction::SUM), Some(Reduction::MEAN)] {
            let a = ce(r).measure(logits(), classes()).to_vec();
            let b = ce(r).measure(logits(), one_hot()).to_vec();
            assert_close(&a, &b);
        }
    }

    #[test]
    fn soft_targets() {
        // l_n = -sum_c p_nc * log softmax(x_n)[c]
        let p = tensor(&[0.1, 0.2, 0.7, 0.5, 0.5, 0.0], &[2, 3]);
        let l = ce(None).measure(logits(), p.clone());
        assert_close(&l.to_vec(), &[0.8076059644443806, 0.9076059644443804]);
        let l = ce(Some(Reduction::MEAN)).measure(logits(), p);
        assert_close(&[l.item()], &[0.8576059644443805]);
    }

    #[test]
    fn single_sample_without_batch_dim() {
        // logits [C] with a class index of shape []
        let l = ce(Some(Reduction::MEAN)).measure(tensor(&[1., 2., 3.], &[3]), tensor(&[2.], &[]));
        assert_close(&[l.item()], &[0.4076059644443806]);
    }

    #[test]
    fn perfect_prediction_has_almost_zero_loss() {
        let l = ce(None).measure(tensor(&[20., 0., 0.], &[1, 3]), tensor(&[0.], &[1]));
        assert!(l.item() >= 0.0 && l.item() < 1e-8, "{}", l.item());
    }

    #[test]
    fn large_logits_do_not_overflow() {
        // exp(1000) overflows f64: needs log-sum-exp (subtract the max first)
        let x = tensor(&[1000., 0., 1000., 0.], &[2, 2]);
        let l = ce(None).measure(x, tensor(&[0., 1.], &[2])).to_vec();
        assert!(l.iter().all(|v| v.is_finite()), "{l:?}");
        assert_close(&l, &[0.0, 1000.0]);
    }

    // ── class weights ────────────────────────────────────────────────────

    #[test]
    fn weight_scales_each_sample_by_its_class() {
        // l_n = -w[y_n] * log softmax(x_n)[y_n]
        let l = CrossEntropyLoss::new(None, Some(weight())).measure(logits(), classes());
        assert_close(&l.to_vec(), &[0.2038029822221903, 0.4222817893333141]);
        let l = CrossEntropyLoss::new(Some(Reduction::SUM), Some(weight()))
            .measure(logits(), classes());
        assert_close(&[l.item()], &[0.6260847715555045]);
    }

    #[test]
    fn weighted_mean_divides_by_the_weights_used() {
        // with class indices, PyTorch's mean is sum(l_n) / sum(w[y_n]),
        // not sum(l_n) / N (which would be 0.31304238577775223)
        let l = CrossEntropyLoss::new(Some(Reduction::MEAN), Some(weight()))
            .measure(logits(), classes());
        assert_close(&[l.item()], &[0.7826059644443806]);
    }

    #[test]
    fn weighted_soft_targets_mean_divides_by_n() {
        // with probabilities: l_n = -sum_c w_c * p_nc * log softmax(x_n)[c], mean over N
        let p = tensor(&[0.1, 0.2, 0.7, 0.5, 0.5, 0.0], &[2, 3]);
        let l = CrossEntropyLoss::new(None, Some(weight())).measure(logits(), p.clone());
        assert_close(&l.to_vec(), &[0.27527056471108363, 0.2519014911110951]);
        let l = CrossEntropyLoss::new(Some(Reduction::MEAN), Some(weight())).measure(logits(), p);
        assert_close(&[l.item()], &[0.26358602791108937]);
    }

    // ── gradients ────────────────────────────────────────────────────────

    #[test]
    fn gradient_is_softmax_minus_target() {
        // d(mean loss)/dx = (softmax(x) - one_hot(y)) / N
        let x = logits();
        ce(Some(Reduction::MEAN))
            .measure(x.clone(), classes())
            .backward();
        let g = x.grad().expect("logits have no gradient").to_vec();
        assert_close(
            &g,
            &[
                0.04501528658519022,
                0.12236423552739879,
                -0.16737952211258916,
                0.33262047788741095,
                -0.37763576447260117,
                0.04501528658519022,
            ],
        );
    }

    #[test]
    fn measure_does_not_modify_its_inputs() {
        let (y, x) = (classes(), logits());
        ce(Some(Reduction::MEAN))
            .measure(x.clone(), y.clone())
            .backward();
        assert_eq!(x.to_vec(), logits().to_vec());
        assert_eq!(y.to_vec(), classes().to_vec());
        assert!(x.is_requires_grad());
    }
}
