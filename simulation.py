"""Generate panels using the Table 1 settings from Bogatyrev & Stoetzer (2026).

Source: 03_Simulation_Code.R (https://doi.org/10.7910/DVN/MPUEIC).
Panels have shape (units, periods, components), with controls and pre-periods first.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, softmax


@dataclass
class PanelParameters:

    level_mean: float = 0.0
    level_sd: float = 1.0
    trend_mean: float = 0.0
    trend_sd: float = math.sqrt(0.5)  
    level_innovation_sd: float = 0.1
    trend_innovation_sd: float = 0.2
    common_noise_sd: float = 0.5
    individual_noise_sd: float = 0.5
    num_components: int = 4
    level_persistence: float = 0.95
    trend_persistence: float = 0.8
    selection_strength: float = 2.0
    treatment_shift: float = 0.5


def treatment_order(rng, score, N_tr, selection_strength):
    """Sample exactly N_tr treated units and place them last."""
    N = len(score)
    probabilities = expit(logit(N_tr / N) + selection_strength * score)
    treated = rng.random(N) < probabilities
    count = treated.sum()

    if count > N_tr:
        remove = rng.choice(np.flatnonzero(treated), count - N_tr, replace=False)
        treated[remove] = False
    elif count < N_tr:
        add = rng.choice(np.flatnonzero(~treated), N_tr - count, replace=False)
        treated[add] = True

    return np.argsort(treated, kind="stable")


def generate_panel(N, T, T_post, N_tr, psi, params=PanelParameters()):
    """Return the observed panel, true ATT, control count and pre-period count."""
    K = params.num_components
    N_co, T_pre = N - N_tr, T - T_post
    rng = np.random.default_rng()

    levels = rng.normal(params.level_mean, params.level_sd, size=(N, K))
    trends = np.zeros_like(levels)
    trends[:, 0] = rng.normal(params.trend_mean, params.trend_sd, size=N)
    score = levels[:, 0] if psi == 1 else trends[:, 0]
    order = treatment_order(rng, score, N_tr, params.selection_strength)
    levels, trends = levels[order], trends[order]

    latent = np.empty((N, T, K))
    for t in range(T):
        level_shock = rng.normal(scale=params.level_innovation_sd, size=(N, K))
        trend_shock = rng.normal(scale=params.trend_innovation_sd, size=(N, K))
        levels = params.level_persistence * levels + trends + level_shock
        trends = params.trend_persistence * trends + trend_shock
        common_shock = rng.normal(scale=params.common_noise_sd, size=K)
        noise = rng.normal(scale=params.individual_noise_sd, size=(N, K))
        latent[:, t] = levels + common_shock + noise

    untreated = softmax(latent[N_co:, T_pre:], axis=-1)
    latent[N_co:, T_pre:, 0] += params.treatment_shift
    Y = softmax(latent, axis=-1)
    true_att = (Y[N_co:, T_pre:] - untreated).mean(axis=(0, 1))
    return Y, true_att, N_co, T_pre
