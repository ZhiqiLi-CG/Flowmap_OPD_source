"""Scale-aligned mixing of several reward components for GRPO.

Reward components live on unrelated scales: the OCR reward is in [0, 1] while
raw PickScore logits sit around 20 with a spread of a few units. A weighted sum
of the raw values is therefore controlled by the units, not by the configured
weights. Here every component is normalised on the gathered rollout batch first,

    r_hat_k = (r_k - mu_k) / (sigma_k + eps),    R = sum_k w_k * r_hat_k,

and the usual group-relative GRPO normalisation is applied to R afterwards.

GRPO subtracts the group mean of R, so mu_k never reaches the advantage and
only sigma_k decides how much a component counts. The modes differ in sigma_k:

    none          raw weighted sum (the behaviour of `multi_score`'s "avg").
    batch         std over the whole gathered batch. It includes the spread
                  between prompts, which GRPO discards, so a component whose
                  score depends strongly on the prompt ends up under-weighted.
    within_group  pooled within-group std, i.e. the RMS deviation from the
                  group mean. This is the spread GRPO actually consumes, so the
                  weights equal the average within-group contribution ratio.
    group         every group is z-scored on its own before the sum. A group in
                  which a component is constant gets nothing from it.
"""

from itertools import combinations

import numpy as np

MODES = ("none", "batch", "within_group", "group")


def _group_inverse(group_keys, size):
    if group_keys is None:
        raise ValueError("group_keys are required for group-aware reward mixing.")
    keys = np.asarray(group_keys).reshape(-1)
    if keys.shape[0] != size:
        raise ValueError(f"group_keys has {keys.shape[0]} entries but the rewards have {size}.")
    _, inverse = np.unique(keys, return_inverse=True)
    return inverse.reshape(-1)


def _group_mean(values, inverse):
    counts = np.bincount(inverse)
    return (np.bincount(inverse, weights=values) / counts)[inverse]


def _group_std(values, inverse):
    centered = values - _group_mean(values, inverse)
    return np.sqrt(_group_mean(centered ** 2, inverse))


def _within_group_std(values, inverse):
    centered = values - _group_mean(values, inverse)
    return float(np.sqrt(np.mean(centered ** 2)))


def _safe_divide(numerator, scale, eps):
    # A component without any spread carries no preference; drop it instead of
    # dividing its offset from the mean by eps.
    scale = np.asarray(scale, dtype=np.float64)
    usable = scale > eps
    return np.where(usable, numerator / np.where(usable, scale + eps, 1.0), 0.0)


def mix_rewards(components, weights, group_keys=None, mode="within_group", eps=1e-6):
    """Normalise every reward component and return their weighted sum.

    Args:
        components: name -> 1-D array of raw rewards, gathered over all processes.
        weights: name -> weight. Every weighted name must be in `components`.
        group_keys: 1-D array of rollout group ids aligned with the rewards.
            Required for the group-aware modes and for the share diagnostics.
        mode: one of `MODES`.
        eps: added to every scale; a scale at or below it marks a dead component.

    Returns:
        (mixed, stats): the mixed reward as a float64 array and a flat dict of
        float diagnostics for logging.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown reward mix mode {mode!r}; expected one of {MODES}.")
    names = list(weights.keys())
    if not names:
        raise ValueError("At least one weighted reward component is required.")
    missing = [name for name in names if name not in components]
    if missing:
        raise KeyError(f"Reward components missing from the scorer output: {missing}")

    values = {name: np.asarray(components[name], dtype=np.float64).reshape(-1) for name in names}
    size = values[names[0]].shape[0]
    for name in names:
        if values[name].shape[0] != size:
            raise ValueError("All reward components must have the same number of samples.")
        if not np.all(np.isfinite(values[name])):
            raise ValueError(f"Reward component {name!r} contains non-finite values.")

    inverse = None
    if group_keys is not None or mode in ("within_group", "group"):
        inverse = _group_inverse(group_keys, size)

    stats = {}
    normalized = {}
    for name in names:
        value = values[name]
        mean = float(value.mean())
        stats[f"{name}_mean"] = mean
        stats[f"{name}_std"] = float(value.std())
        if inverse is not None:
            stats[f"{name}_within_group_std"] = _within_group_std(value, inverse)
            # Groups in which this component cannot rank the samples, e.g. OCR already perfect everywhere.
            group_std = _group_std(value, inverse)
            stats[f"{name}_zero_std_ratio"] = float(np.mean(np.bincount(inverse, weights=group_std <= eps) > 0))

        if mode == "none":
            normalized[name] = value
            continue
        if mode == "batch":
            scale = value.std()
            centered = value - mean
        elif mode == "within_group":
            scale = _within_group_std(value, inverse)
            centered = value - mean
        else:
            scale = _group_std(value, inverse)
            centered = value - _group_mean(value, inverse)
        normalized[name] = _safe_divide(centered, scale, eps)
        if mode != "group":
            stats[f"{name}_scale"] = float(scale)

    mixed = np.zeros(size, dtype=np.float64)
    for name in names:
        mixed += float(weights[name]) * normalized[name]

    if inverse is not None:
        # Share of the within-group signal that each weighted component supplies.
        contributions = {
            name: abs(float(weights[name])) * _within_group_std(normalized[name], inverse) for name in names
        }
        total = sum(contributions.values())
        for name in names:
            stats[f"{name}_share"] = contributions[name] / total if total > 0 else 0.0
        for first, second in combinations(names, 2):
            a = values[first] - _group_mean(values[first], inverse)
            b = values[second] - _group_mean(values[second], inverse)
            denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
            stats[f"within_group_corr_{first}_{second}"] = float(np.sum(a * b) / denom) if denom > 0 else 0.0

    return mixed, stats
