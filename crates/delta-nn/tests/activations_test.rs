#[cfg(test)]
mod tests {
    use delta_nn::functional as F;

    #[test]
    fn sigmoid() {
        let t = delta_tensor::tensor(&[0.0], &[1]);
        let t_act = F::sigmoid(t);
        assert_eq!(t_act.item(), 0.5);
    }

    #[test]
    fn relu() {
        let t = delta_tensor::tensor(&[0.0], &[1]);
        let t_act = F::relu(t);
        assert_eq!(t_act.item(), 0.0);

        let t = delta_tensor::tensor(&[-20.0], &[1]);
        let t_act = F::relu(t);
        assert_eq!(t_act.item(), 0.0);

        let t = delta_tensor::tensor(&[100.0], &[1]);
        let t_act = F::relu(t);
        assert_eq!(t_act.item(), 100.0);
    }

    #[test]
    fn relu_backward_adds_to_other_gradients() {
        // d(relu(x) + x)/dx = 2 where x > 0, else 1. ReLU backward used to
        // overwrite the gradient, losing the `+ x` part.
        let x = delta_tensor::tensor(&[-1.0, 2.0], &[2]);
        (F::relu(x.clone()) + x.clone()).sum(None, false).backward();
        assert_eq!(x.grad().unwrap().to_vec(), vec![1.0, 2.0]);
    }
}
