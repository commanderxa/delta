from typing import Sequence
from delta import Tensor

class _Optimizer:
    """Methods shared by every optimizer."""

    @property
    def lr(self) -> float: ...
    @property
    def is_maximize(self) -> bool: ...
    def step(self) -> None:
        """Updates the parameters from their gradients; skips those without one."""
    def zero_grad(self) -> None:
        """Drops the gradients (`grad` becomes `None`)."""
    def change_lr(self, gamma: float) -> None:
        """Multiplies the learning rate by `gamma`."""
    def maximize(self) -> None: ...
    def minimize(self) -> None: ...

class SGD(_Optimizer):
    """`p = p - lr·g`"""

    def __init__(self, parameters: Sequence[Tensor], lr: float) -> None: ...

class Adagrad(_Optimizer):
    """`s = s + g²; p = p - lr·g / (√s + ε)`"""

    def __init__(self, parameters: Sequence[Tensor], lr: float = 1e-2) -> None: ...

class RMSprop(_Optimizer):
    """`v = α·v + (1-α)·g²; p = p - lr·g / (√v + ε)`"""

    def __init__(
        self, parameters: Sequence[Tensor], lr: float = 1e-2, alpha: float = 0.99
    ) -> None: ...

class Adam(_Optimizer):
    """Momentum plus per-element step sizes, with bias correction."""

    def __init__(
        self,
        parameters: Sequence[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
    ) -> None: ...

class AdamW(_Optimizer):
    """Adam with decoupled weight decay: `p = p·(1 - lr·weight_decay)` each step."""

    def __init__(
        self,
        parameters: Sequence[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 1e-2,
    ) -> None: ...

class Lion(_Optimizer):
    """`p = p - lr·sign(β1·m + (1-β1)·g)`, then `m = β2·m + (1-β2)·g`."""

    def __init__(
        self,
        parameters: Sequence[Tensor],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
    ) -> None: ...
