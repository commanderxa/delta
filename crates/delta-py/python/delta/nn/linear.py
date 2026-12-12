from . import Module
from .. import _delta as _C


class Linear(Module):

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self._impl = _C.nn._Linear(in_features, out_features, bias)
        self.weight = self._impl.weight  # Parameter -> registered by Module.__setattr__
        self.bias = self._impl.bias  # Parameter or None

    def forward(self, x):
        return self._impl.forward(x)
