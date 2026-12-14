"""Generate panels using the Table 1 settings from Bogatyrev & Stoetzer (2026).

Source: 03_Simulation_Code.R (https://doi.org/10.7910/DVN/MPUEIC).
Panels have shape (units, periods, components), with controls and pre-periods first.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, softmax


@dataclass(frozen=True)
class PanelParameters:
    """Initial levels apply to all components. The initial trend and treatment shift apply to the first."""

    level_mean: float = 0.0
    level_sd: float = 1.0
    trend_mean: float = 0.0
    trend_sd: float = math.sqrt(0.5)  # The R code uses 0.5 as the initial variance.
    level_innovation_sd: float = 0.1
    trend_innovation_sd: float = 0.2
    common_noise_sd: float = 0.5
    individual_noise_sd: float = 0.5
    components: int = 4
    level_persistence: float = 0.95
    trend_persistence: float = 0.8
    selection_strength: float = 2.0
    treatment_shift: float = 0.5


def treatment_order(rng, score, N1, selection_strength):
    """Sample exactly N1 treated units and place them last."""
    N = len(score)
    probabilities = expit(logit(N1 / N) + selection_strength * score)
    treated = rng.random(N) < probabilities
    count = treated.sum()

    if count > N1:
        remove = rng.choice(np.flatnonzero(treated), count - N1, replace=False)
        treated[remove] = False
    elif count < N1:
        add = rng.choice(np.flatnonzero(~treated), N1 - count, replace=False)
        treated[add] = True

    return np.argsort(treated, kind="stable")


def generate_panel(seed, N, T, Tpost, N1, psi, params=PanelParameters()):
    """Return the observed panel, true ATT, control count and pre-period count."""
    K = params.components
    Nco, T0 = N - N1, T - Tpost
    rng = np.random.default_rng(seed)

    levels = rng.normal(params.level_mean, params.level_sd, size=(N, K))
    trends = np.zeros_like(levels)
    trends[:, 0] = rng.normal(params.trend_mean, params.trend_sd, size=N)
    score = levels[:, 0] if psi == 1 else trends[:, 0]
    order = treatment_order(rng, score, N1, params.selection_strength)
    levels, trends = levels[order], trends[order]

    latent = np.empty((N, T, K))
    # Assignment uses the state at time 0. Index 0 stores period 1, after one transition.
    for t in range(T):
        level_shock = rng.normal(scale=params.level_innovation_sd, size=(N, K))
        trend_shock = rng.normal(scale=params.trend_innovation_sd, size=(N, K))
        levels = params.level_persistence * levels + trends + level_shock
        trends = params.trend_persistence * trends + trend_shock
        common_shock = rng.normal(scale=params.common_noise_sd, size=K)
        noise = rng.normal(scale=params.individual_noise_sd, size=(N, K))
        latent[:, t] = levels + common_shock + noise

    untreated = softmax(latent[Nco:, T0:], axis=-1)
    latent[Nco:, T0:, 0] += params.treatment_shift
    Y = softmax(latent, axis=-1)
    true_att = (Y[Nco:, T0:] - untreated).mean(axis=(0, 1))
    return Y, true_att, Nco, T0
