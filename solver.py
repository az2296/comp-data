"""Extrinsic and intrinsic SDID for panels indexed by unit, period and component.

The first N_co units are controls and the first T_pre periods precede treatment.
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


def unit_gap(panel, N_co, T_pre, ridge):
    """Fit unit weights with a vector intercept and return each period's treated-control gap."""
    pre = center(panel[:, :T_pre], axis=1)
    omega = simplex_weights(pre[:N_co], pre[N_co:].mean(axis=0), ridge)
    controls, treated = panel[:N_co], panel[N_co:]
    return treated.mean(axis=0) - np.average(controls, axis=0, weights=omega)


def estimate_extrinsic_sdid(Y, N_co, T_pre):
    """Fit one set of time weights for the average post-treatment composition."""
    N, T, K = Y.shape
    controls = Y[:N_co]
    variance = np.diff(controls[:, :T_pre], axis=1).var(ddof=1)
    xi2 = math.sqrt((N - N_co) * (T - T_pre) * K) * variance
    gap = unit_gap(Y, N_co, T_pre, xi2 * T_pre)

    # Center each component over controls to fit the time-weight intercept.
    periods = center(controls, axis=0).swapaxes(0, 1)
    post_mean = periods[T_pre:].mean(axis=0)
    lam = simplex_weights(periods[:T_pre], post_mean, 1e-12 * variance * N_co)
    return gap[T_pre:].mean(axis=0) - lam @ gap[:T_pre]


def estimate_intrinsic_sdid(Y, N_co, T_pre):
    """Fit period-specific shifts in centered log-ratios, then average effects in proportions."""
    Z = center(np.log(Y), axis=-1)
    N, T, K = Z.shape
    controls, treated = Z[:N_co], Z[N_co:]
    changes = np.diff(controls[:, :T_pre], axis=1)
    variance = changes.var(axis=(0, 1)).sum() / (K - 1)
    eta = math.sqrt((N - N_co) * (T - T_pre) * (K - 1)) * variance
    gap = unit_gap(Z, N_co, T_pre, eta * T_pre)

    periods = center(controls, axis=0).swapaxes(0, 1)
    time_ridge = 1e-12 * variance * N_co
    shifts = []
    for t in range(T_pre, T):
        lam = simplex_weights(periods[:T_pre], periods[t], time_ridge)
        shifts.append(gap[t] - lam @ gap[:T_pre])

    counterfactual = softmax(treated[:, T_pre:] - shifts, axis=-1)
    return (Y[N_co:, T_pre:] - counterfactual).mean(axis=(0, 1))
