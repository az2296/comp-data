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
    """Fit nonnegative weights summing to one, one per candidate along the first axis.

    The loss sums squared errors, so callers scale the penalty by the number
    of periods (unit fit) or controls (time fit) used in the mean squared loss.
    """
    n = len(candidates)
    design = candidates.reshape(n, -1).T
    weights = cp.Variable(n, nonneg=True)
    loss = cp.sum_squares(design @ weights - target.ravel()) + ridge * cp.sum_squares(weights)
    problem = cp.Problem(cp.Minimize(loss), [cp.sum(weights) == 1])
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-11)
    return weights.value


def unit_weights(pre, N_co, ridge):
    """Center each unit over pre-periods to eliminate the vector intercept."""
    pre = center(pre, axis=1)
    return simplex_weights(pre[:N_co], pre[N_co:].mean(axis=0), ridge)


def unit_gap(controls, treated, omega):
    """Return the treated minus synthetic control gap for each period and component."""
    return treated.mean(axis=0) - np.average(controls, axis=0, weights=omega)


def estimate_extrinsic_sdid(Y, N_co, T_pre):
    """Fit one set of time weights for the average post-treatment composition."""
    N, T, K = Y.shape
    controls, treated = Y[:N_co], Y[N_co:]
    variance = np.diff(controls[:, :T_pre], axis=1).var(ddof=1)
    xi2 = math.sqrt((N - N_co) * (T - T_pre) * K) * variance
    omega = unit_weights(Y[:, :T_pre], N_co, xi2 * T_pre)

    # Center each component over controls to fit the time-weight intercept.
    periods = center(controls, axis=0).swapaxes(0, 1)
    post_mean = periods[T_pre:].mean(axis=0)
    lam = simplex_weights(periods[:T_pre], post_mean, 1e-12 * variance * N_co)

    gap = unit_gap(controls, treated, omega)
    return gap[T_pre:].mean(axis=0) - lam @ gap[:T_pre]


def estimate_intrinsic_sdid(Y, N_co, T_pre):
    """Fit period-specific shifts in centered log-ratios, then average effects in proportions."""
    N, T, K = Y.shape
    N_tr, T_post = N - N_co, T - T_pre

    # Step 1. Apply clr map to data. 
    Z = center(np.log(Y), axis=-1)
    controls, treated = Z[:N_co], Z[N_co:]

    # Step 2. Fit unit weights.
    changes = np.diff(controls[:, :T_pre], axis=1)
    sigma2 = changes.var(axis=(0, 1)).sum() / (K - 1)
    eta = math.sqrt(N_tr * T_post * (K - 1)) * sigma2
    omega = unit_weights(Z[:, :T_pre], N_co, eta * T_pre)

    # Step 3. Fit time weights.
    periods = center(controls, axis=0).swapaxes(0, 1)
    time_ridge = 1e-12 * sigma2 * N_co
    lam = np.stack([
        simplex_weights(periods[:T_pre], target, time_ridge)
        for target in periods[T_pre:]
    ])

    # Step 4. Estimate counterfactuals in CLR space.
    gap = unit_gap(controls, treated, omega)
    tau = gap[T_pre:] - lam @ gap[:T_pre]
    counterfactual_clr = treated[:, T_pre:] - tau

    # Step 5. Map counterfactuals estimates back to the simplex. 
    counterfactual = softmax(counterfactual_clr, axis=-1)

    # Step 6. Average effects over treated units and post-treatment periods.
    att_by_period = (Y[N_co:, T_pre:] - counterfactual).mean(axis=0)
    return att_by_period.mean(axis=0)
