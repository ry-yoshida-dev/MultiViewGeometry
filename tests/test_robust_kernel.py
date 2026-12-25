import functools
import math
from collections.abc import Callable

import numpy as np
import pytest

from multi_view_geometry import (
    HuberRobustKernel,
    RobustKernel,
    RobustKernelMethod,
    ScaledRobustKernel,
)

SQUARED_NORMS = np.array([0.0, 1e-6, 0.004, 0.01, 0.05, 1.0, 30.0])
SCALE = 0.1
KERNELS = [
    method.build(SCALE if method.is_scaled else None) for method in RobustKernelMethod
]


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernels_are_normalized_and_weights_are_derivatives(
    kernel: RobustKernel,
) -> None:
    costs = kernel.costs(SQUARED_NORMS)
    weights = kernel.weights(SQUARED_NORMS)
    assert costs[0] == 0.0
    assert weights[0] == 1.0
    assert np.all((weights > 0.0) & (weights <= 1.0))
    step = 1e-7 * np.maximum(SQUARED_NORMS, 1e-3)
    derivatives = (
        kernel.costs(SQUARED_NORMS + step)
        - kernel.costs(np.maximum(SQUARED_NORMS - step, 0.0))
    ) / (SQUARED_NORMS + step - np.maximum(SQUARED_NORMS - step, 0.0))
    np.testing.assert_allclose(derivatives, weights, rtol=1e-5)


@pytest.mark.parametrize("kernel", KERNELS)
def test_convexity_matches_the_cost_of_a_residual(kernel: RobustKernel) -> None:
    residuals = np.linspace(0.0, 2.0, 201)
    costs = kernel.costs(residuals**2)
    second_differences = costs[2:] - 2.0 * costs[1:-1] + costs[:-2]
    assert bool(np.all(second_differences > -1e-12)) is kernel.is_convex


def test_only_the_squared_kernel_is_not_robust() -> None:
    assert [
        method
        for method, kernel in zip(RobustKernelMethod, KERNELS, strict=True)
        if not kernel.is_robust
    ] == [RobustKernelMethod.SQUARED]
    assert all(
        isinstance(kernel, ScaledRobustKernel) for kernel in KERNELS if kernel.is_robust
    )


def test_the_half_norm_grows_as_the_square_root_of_the_residual() -> None:
    kernel = RobustKernelMethod.HALF_NORM.build(SCALE)
    residuals = np.array([1e3, 1e5])
    costs = kernel.costs(residuals**2)
    np.testing.assert_allclose(
        costs, 4.0 * math.pow(SCALE, 1.5) * np.sqrt(residuals), rtol=1e-2
    )


@pytest.mark.parametrize(
    "create",
    [
        functools.partial(HuberRobustKernel, 0.0),
        functools.partial(HuberRobustKernel, math.inf),
        functools.partial(RobustKernelMethod.CAUCHY.build, -1.0),
        RobustKernelMethod.CAUCHY.build,
        functools.partial(RobustKernelMethod.SQUARED.build, 1.0),
    ],
)
def test_invalid_widths_are_rejected(create: Callable[[], RobustKernel]) -> None:
    with pytest.raises(ValueError, match="Invalid scale"):
        _ = create()
