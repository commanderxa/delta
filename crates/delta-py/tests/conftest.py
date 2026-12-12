"""Shared helpers for the delta Python tests."""

import pytest

import delta

EPS = 1e-6
TOL = 1e-5


def values(t):
    """All elements of a tensor (or Parameter) as a flat list, row-major."""
    return t.to_list()


def gradcheck(f, *inputs):
    """Compare autograd gradients of `sum(f(*xs))` with central differences.

    `inputs` are (data, shape) pairs given as nested lists; every call builds
    fresh leaf tensors so no gradient leaks between evaluations.
    """

    def leaves(datas):
        return [delta.tensor(d) for d in datas]

    def loss(datas):
        return f(*leaves(datas)).sum()

    xs = leaves(inputs)
    f(*xs).sum().backward()
    analytic = [x.grad for x in xs]

    flat = [values(delta.tensor(d)) for d in inputs]
    shapes = [delta.tensor(d).shape for d in inputs]
    for i in range(len(inputs)):
        for j in range(len(flat[i])):

            def at(step):
                perturbed = [list(v) for v in flat]
                perturbed[i][j] += step
                datas = [
                    delta.tensor(v).reshape(s) for v, s in zip(perturbed, shapes)
                ]
                return values(f(*datas).sum())[0]

            numeric = (at(EPS) - at(-EPS)) / (2 * EPS)
            assert analytic[i][j] == pytest.approx(numeric, rel=TOL, abs=TOL), (
                f"input {i}[{j}]: autograd {analytic[i][j]}, numeric {numeric}"
            )
