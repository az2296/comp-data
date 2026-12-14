"""Extrinsic and intrinsic SDID for panels indexed by unit, period and component.

The first Nco units are controls and the first T0 periods precede treatment.
"""

import math

import cvxpy as cp
import numpy as np
from scipy.special import softmax


def center(values, axis):
    return values - values.mean(axis=axis, keepdims=True)


def simplex_weights(candidates, target, ridge):
    """Fit nonnegative weights summing to one, one per candidate along the first axis."""
    n = len(candidates)
    design = candidates.reshape(n, -1).T
    weights = cp.Variable(n, nonneg=True)
    loss = cp.sum_squares(design @ weights - target.ravel()) + ridge * cp.sum_squares(weights)
    problem = cp.Problem(cp.Minimize(loss), [cp.sum(weights) == 1])
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-11)
    return weights.value


def unit_gap(panel, Nco, T0, ridge):
    """Fit unit weights with a vector intercept and return each period's treated-control gap."""
    pre = center(panel[:, :T0], axis=1)
    omega = simplex_weights(pre[:Nco], pre[Nco:].mean(axis=0), ridge)
    controls, treated = panel[:Nco], panel[Nco:]
    return treated.mean(axis=0) - np.average(controls, axis=0, weights=omega)


def estimate_extrinsic_sdid(Y, Nco, T0):
    """Fit one set of time weights for the average post-treatment composition."""
    N, T, K = Y.shape
    controls = Y[:Nco]
    variance = np.diff(controls[:, :T0], axis=1).var(ddof=1)
    xi2 = math.sqrt((N - Nco) * (T - T0) * K) * variance
    gap = unit_gap(Y, Nco, T0, xi2 * T0)

    # Center each component over controls to fit the time-weight intercept.
    periods = center(controls, axis=0).swapaxes(0, 1)
    post_mean = periods[T0:].mean(axis=0)
    lam = simplex_weights(periods[:T0], post_mean, 1e-12 * variance * Nco)
    return gap[T0:].mean(axis=0) - lam @ gap[:T0]


def estimate_intrinsic_sdid(Y, Nco, T0):
    """Fit period-specific shifts in centered log-ratios, then average effects in proportions."""
    Z = center(np.log(Y.clip(min=1e-300)), axis=-1)
    N, T, K = Z.shape
    controls, treated = Z[:Nco], Z[Nco:]
    changes = np.diff(controls[:, :T0], axis=1)
    variance = max(1e-12, changes.var(axis=(0, 1)).sum() / (K - 1))
    eta = math.sqrt((N - Nco) * (T - T0) * (K - 1)) * variance
    gap = unit_gap(Z, Nco, T0, eta * T0)

    periods = center(controls, axis=0).swapaxes(0, 1)
    time_ridge = 1e-12 * variance * Nco
    shifts = []
    for t in range(T0, T):
        lam = simplex_weights(periods[:T0], periods[t], time_ridge)
        shifts.append(gap[t] - lam @ gap[:T0])

    counterfactual = softmax(treated[:, T0:] - shifts, axis=-1)
    return (Y[Nco:, T0:] - counterfactual).mean(axis=(0, 1))
