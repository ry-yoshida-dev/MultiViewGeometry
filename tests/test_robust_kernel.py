import numpy as np
import pytest

from multi_view_geometry import RobustKernel

SQUARED_NORMS = np.array([0.0, 1e-6, 0.004, 0.01, 0.05, 1.0, 30.0])
SCALE = 0.1


@pytest.mark.parametrize("kernel", list(RobustKernel))
def test_kernels_are_normalized_and_weights_are_derivatives(
    kernel: RobustKernel,
) -> None:
    costs = kernel.costs(SQUARED_NORMS, SCALE)
    weights = kernel.weights(SQUARED_NORMS, SCALE)
    assert costs[0] == 0.0
    assert weights[0] == 1.0
    assert np.all((weights > 0.0) & (weights <= 1.0))
    step = 1e-7 * np.maximum(SQUARED_NORMS, 1e-3)
    derivatives = (
        kernel.costs(SQUARED_NORMS + step, SCALE)
        - kernel.costs(np.maximum(SQUARED_NORMS - step, 0.0), SCALE)
    ) / (SQUARED_NORMS + step - np.maximum(SQUARED_NORMS - step, 0.0))
    np.testing.assert_allclose(derivatives, weights, rtol=1e-5)


@pytest.mark.parametrize("kernel", list(RobustKernel))
def test_convexity_matches_the_cost_of_a_residual(kernel: RobustKernel) -> None:
    residuals = np.linspace(0.0, 2.0, 201)
    costs = kernel.costs(residuals**2, SCALE)
    second_differences = costs[2:] - 2.0 * costs[1:-1] + costs[:-2]
    assert bool(np.all(second_differences > -1e-12)) is kernel.is_convex


def test_only_the_squared_kernel_is_not_robust() -> None:
    assert [kernel for kernel in RobustKernel if not kernel.is_robust] == [
        RobustKernel.SQUARED
    ]
