"""Scale-aligned mixing of several reward components for GRPO.

Reward components live on unrelated scales: the OCR reward is in [0, 1] while raw PickScore logits sit around 20
with a spread of a few units. A weighted sum of the raw values is therefore controlled by the units, not by the
configured weights. Here every component is normalised on the gathered rollout batch first,

    r_hat_k = (r_k - mu_k) / (sigma_k + eps),    R = sum_k w_k * r_hat_k,

and the usual group-relative GRPO normalisation is applied to R afterwards.

GRPO subtracts the group mean of R, so mu_k never reaches the advantage and only sigma_k decides how much a
component counts. The modes differ in sigma_k:

    none          raw weighted sum (the behaviour of `multi_score`'s "avg").
    batch         std over the whole gathered batch. It includes the spread between prompts, which GRPO
                  discards, so a component whose score depends strongly on the prompt ends up under-weighted.
    within_group  pooled within-group std, i.e. the RMS deviation from the group mean. This is the spread GRPO
                  actually consumes, so the weights equal the average within-group contribution ratio.
    group         every group is z-scored on its own before the sum. A group in which a component is constant
                  gets nothing from it.

Missing components. A component may be undefined for some rollout groups (NaN): the OCR reward has no target on
a PickScore prompt. A group must be scored as a whole (all NaN or none). Samples are split by their availability
pattern (which components exist) and every component is normalised per pattern, so e.g. PickScore keeps the
configured share inside OCR-prompt groups while PickScore-only groups are z-scored on their own. The weights of
the available components are renormalised to the full weight sum, so a PickScore-only group gets the full
advantage magnitude instead of the 0.3 share.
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


def _reindex(inverse, selection):
    return np.unique(inverse[selection], return_inverse=True)[1].reshape(-1)


def _normalise(values, inverse, mode, eps):
    """Normalised values and the scale used, for one component on one availability pattern."""
    if mode == "none":
        return values, None
    if mode == "batch":
        scale = values.std()
        centered = values - values.mean()
    elif mode == "within_group":
        scale = _within_group_std(values, inverse)
        centered = values - values.mean()
    else:
        scale = _group_std(values, inverse)
        centered = values - _group_mean(values, inverse)
    return _safe_divide(centered, scale, eps), (None if mode == "group" else float(scale))


def mix_rewards(components, weights, group_keys=None, mode="within_group", eps=1e-6):
    """Normalise every reward component and return their weighted sum.

    Args:
        components: name -> 1-D array of raw rewards, gathered over all processes. NaN marks a component that
            is undefined for a sample; it must then be undefined for the whole rollout group.
        weights: name -> weight. Every weighted name must be in `components`.
        group_keys: 1-D array of rollout group ids aligned with the rewards. Required for the group-aware
            modes, for the share diagnostics and whenever a component is missing somewhere.
        mode: one of `MODES`.
        eps: added to every scale; a scale at or below it marks a dead component.

    Returns:
        (mixed, stats): the mixed reward as a float64 array without NaN and a flat dict of float diagnostics.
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
        if np.any(np.isinf(values[name])):
            raise ValueError(f"Reward component {name!r} contains infinite values.")
    available = {name: ~np.isnan(values[name]) for name in names}
    any_missing = any(not available[name].all() for name in names)

    inverse = None
    if group_keys is not None or mode in ("within_group", "group") or any_missing:
        inverse = _group_inverse(group_keys, size)
        counts = np.bincount(inverse)
        for name in names:
            fraction = np.bincount(inverse, weights=available[name]) / counts
            if np.any((fraction > 0) & (fraction < 1)):
                raise ValueError(
                    f"Reward component {name!r} is defined for only part of a rollout group; "
                    "a group must be scored as a whole."
                )

    stats = {}
    for name in names:
        have = available[name]
        if inverse is not None:
            stats[f"{name}_missing_ratio"] = float(np.mean(np.bincount(inverse, weights=~have) > 0))
        if not have.any():
            continue
        value = values[name][have]
        stats[f"{name}_mean"] = float(value.mean())
        stats[f"{name}_std"] = float(value.std())
        if inverse is not None:
            sub_inverse = _reindex(inverse, have)
            stats[f"{name}_within_group_std"] = _within_group_std(value, sub_inverse)
            # Groups in which this component cannot rank the samples, e.g. OCR already perfect everywhere.
            group_std = _group_std(value, sub_inverse)
            stats[f"{name}_zero_std_ratio"] = float(np.mean(np.bincount(sub_inverse, weights=group_std <= eps) > 0))

    # Availability pattern of every sample: bit k set when component k is defined.
    pattern = np.zeros(size, dtype=np.int64)
    for k, name in enumerate(names):
        pattern |= available[name].astype(np.int64) << k
    full_pattern = (1 << len(names)) - 1

    normalized = {name: np.zeros(size, dtype=np.float64) for name in names}
    for code in np.unique(pattern):
        if code == 0:
            continue
        selection = pattern == code
        present = [name for k, name in enumerate(names) if code >> k & 1]
        suffix = "" if code == full_pattern else "_" + "_".join(present) + "_only"
        sub_inverse = _reindex(inverse, selection) if inverse is not None else None
        for name in present:
            normalized[name][selection], scale = _normalise(values[name][selection], sub_inverse, mode, eps)
            if scale is not None:
                stats[f"{name}_scale{suffix}"] = scale

    # Weighted sum over the available components, rescaled to the full weight sum.
    weight_sum = float(sum(float(weights[name]) for name in names))
    numerator = np.zeros(size, dtype=np.float64)
    denominator = np.zeros(size, dtype=np.float64)
    for name in names:
        numerator += float(weights[name]) * available[name] * normalized[name]
        denominator += float(weights[name]) * available[name]
    scored = denominator != 0
    mixed = np.where(scored, numerator * (weight_sum / np.where(scored, denominator, 1.0)), 0.0)
    stats["no_reward_ratio"] = float(np.mean(~scored))

    full = pattern == full_pattern
    if inverse is not None and full.any() and len(names) > 1:
        # Share of the within-group signal that each weighted component supplies where all of them exist.
        full_inverse = _reindex(inverse, full)
        contributions = {
            name: abs(float(weights[name])) * _within_group_std(normalized[name][full], full_inverse) for name in names
        }
        total = sum(contributions.values())
        for name in names:
            stats[f"{name}_share"] = contributions[name] / total if total > 0 else 0.0
        for first, second in combinations(names, 2):
            a = values[first][full] - _group_mean(values[first][full], full_inverse)
            b = values[second][full] - _group_mean(values[second][full], full_inverse)
            denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
            stats[f"within_group_corr_{first}_{second}"] = float(np.sum(a * b) / denom) if denom > 0 else 0.0
    elif inverse is not None and len(names) == 1:
        name = names[0]
        if full.any():
            stats[f"{name}_share"] = 1.0 if available[name].any() else 0.0

    return mixed, stats
