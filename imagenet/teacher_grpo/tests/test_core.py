"""Run: python -m pytest tests/test_core.py -q   (CPU is enough)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diversity_reward import (gpmi_individual_rewards, gpmi_reward, individual_rewards, median_sq_dist,  # noqa: E402
                              mmd_individual_rewards, mmd_reward, rbf_kernel_fn, set_reward)
from flowmap_policy import (cm_t0_step, compute_log_prob, flowmap_schedule, gaussian_step, post_flow_sde_step,  # noqa: E402
                            random_node_schedule, rollout, sample_deterministic)


def _feats(m=7, n=20, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, d, generator=g) * 3 + 1, torch.randn(n, d, generator=g) * 3


def test_mmd_leave_one_out_matches_bruteforce():
    zg, zr = _feats()
    ind, full = mmd_individual_rewards(zg, zr)
    assert torch.allclose(full, mmd_reward(zg, zr))
    for m in range(len(zg)):
        keep = [i for i in range(len(zg)) if i != m]
        assert torch.allclose(ind[m], mmd_reward(zg, zr) - mmd_reward(zg[keep], zr), atol=1e-9)


def test_mmd_rbf_leave_one_out_matches_bruteforce():
    zg, zr = _feats()
    kernel = rbf_kernel_fn(zr, 0.5)
    ind, full = individual_rewards(zg, zr, "mmd_rbf", rbf_scale=0.5)
    assert abs(full - set_reward(zg, zr, "mmd_rbf", rbf_scale=0.5)) < 1e-12
    for m in range(len(zg)):
        keep = [i for i in range(len(zg)) if i != m]
        expected = mmd_reward(zg, zr, kernel) - mmd_reward(zg[keep], zr, kernel)
        assert torch.allclose(ind[m].double(), expected, atol=1e-6)


def test_gpmi_leave_one_out_matches_bruteforce():
    zg, zr = _feats()
    sigma2 = median_sq_dist(zr.double())
    ind, full = gpmi_individual_rewards(zg, zr)
    assert torch.allclose(full, gpmi_reward(zg, zr, sigma2))
    for m in range(len(zg)):
        keep = [i for i in range(len(zg)) if i != m]
        assert torch.allclose(ind[m], full - gpmi_reward(zg[keep], zr, sigma2), atol=1e-8)


def test_rewards_prefer_diverse_sets():
    """A set that covers the reference distribution must beat a collapsed set for both rewards."""
    g = torch.Generator().manual_seed(1)
    zr = torch.randn(50, 32, generator=g)
    diverse = torch.randn(12, 32, generator=g)
    collapsed = diverse[:1] + 0.01 * torch.randn(12, 32, generator=g)
    assert mmd_reward(diverse, zr) > mmd_reward(collapsed, zr)
    assert gpmi_reward(diverse, zr) > gpmi_reward(collapsed, zr)


def test_duplicate_gets_lowest_individual_reward():
    g = torch.Generator().manual_seed(2)
    zr = torch.randn(50, 32, generator=g)
    zg = torch.randn(8, 32, generator=g)
    zg[1] = zg[0]  # exact duplicate pair
    for kind in ("mmd", "gpmi"):
        ind, _ = individual_rewards(zg, zr, kind)
        assert set(ind.argsort()[:2].tolist()) == {0, 1}, kind


def test_subset_partition_covers_group():
    zg, zr = _feats(m=12)
    ind, _ = individual_rewards(zg, zr, "mmd", set_size=4, generator=torch.Generator().manual_seed(0))
    assert ind.shape == (12,) and torch.isfinite(ind).all()


class _ToyModel(torch.nn.Module):
    in_channels = 4

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.3))

    def forward(self, x, t, h, y):
        return self.w * x + (t - 0.5 * h).view(-1, 1, 1, 1) + 0.01 * y.view(-1, 1, 1, 1)


def test_schedule_matches_reference_nodes():
    s = flowmap_schedule(5, 0.05, 1.0, "cpu")
    assert torch.allclose(s["t"], torch.tensor([1.0, 0.7625, 0.525, 0.2875, 0.05]))
    assert torch.allclose(s["r"], torch.tensor([0.7625, 0.525, 0.2875, 0.05, 0.0]))
    assert s["valid"].tolist() == [True, True, True, True, False]
    assert torch.allclose(s["h"], s["t"] - s["r"])


def test_rollout_logprob_is_reproduced_and_differentiable():
    model = _ToyModel()
    sched = flowmap_schedule(5, 0.05, 1.0, "cpu")
    z, y = torch.randn(6, 4, 8, 8), torch.arange(6)
    out = rollout(model, z, y, sched, 0.7, generator=torch.Generator().manual_seed(0))
    assert out["latents"].shape == (6, 4, 4, 8, 8) and out["log_probs"].shape == (6, 4)
    sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y}
    for j in range(4):
        _, logp, _, _ = compute_log_prob(model, sample, j, sched, 0.7)
        assert torch.allclose(logp, out["log_probs"][:, j], atol=1e-6)
    logp.sum().backward()
    assert model.w.grad is not None and torch.isfinite(model.w.grad)


def test_random_nodes_rollout_logprob_is_reproduced_from_stored_times():
    """Per-sample random grids: valid node ordering / gaps, the same number of stochastic transitions as the fixed
    grid, per-sample times stored by rollout(), and compute_log_prob() reproducing the rollout log-probs from them."""
    g = torch.Generator().manual_seed(0)
    sched = random_node_schedule(6, 5, g, "cpu", min_gap=0.01)
    assert sched["t"].shape == (5, 6) and sched["valid"].tolist() == [True, True, True, True, False]
    nodes = torch.cat([sched["t"], sched["r"][-1:]], 0)  # [6 nodes, B]
    assert torch.all(nodes[0] == 1) and torch.all(nodes[-1] == 0)
    assert torch.all(nodes[:-1] - nodes[1:] >= 0.01), "adjacent gaps below min_gap must have been redrawn"
    assert not torch.allclose(sched["t"][1], sched["t"][1].mean().expand(6)), "grids differ across samples"
    model = _ToyModel()
    z, y = torch.randn(6, 4, 8, 8), torch.arange(6)
    out = rollout(model, z, y, sched, 0.7, generator=torch.Generator().manual_seed(0))
    assert out["latents"].shape == (6, 4, 4, 8, 8) and out["t"].shape == (6, 4)
    assert torch.allclose(out["t"], sched["t"][:4].t()) and torch.allclose(out["h"], out["t"] - out["r"])
    sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y,
              "t": out["t"], "r": out["r"], "h": out["h"]}
    perm = torch.tensor([3, 0, 5])  # a minibatch keeps its own times
    sub = {k: v[perm] for k, v in sample.items()}
    for j in range(4):
        _, logp, _, _ = compute_log_prob(model, sub, j, sched, 0.7)
        assert torch.allclose(logp, out["log_probs"][perm, j], atol=1e-6)
    logp.sum().backward()
    assert model.w.grad is not None and torch.isfinite(model.w.grad)
    # the fixed-grid path is untouched: no stored times -> schedule times
    fixed = flowmap_schedule(5, 0.05, 1.0, "cpu")
    out_f = rollout(model, z, y, fixed, 0.7, generator=torch.Generator().manual_seed(0))
    assert "t" not in out_f


def test_random_nodes_cm_t0_uses_per_sample_renoising_std():
    """Random grids with the consistency kernel (sCM teacher): the std of a transition is c * r with the per-sample
    target time, both in the rollout and in compute_log_prob(), which receives the fixed evaluation grid as in
    training and must not take the std from it."""
    g = torch.Generator().manual_seed(0)
    sched = random_node_schedule(6, 5, g, "cpu", min_gap=0.01, kernel="cm_t0", cm_noise_level=0.8)
    assert sched["cm_stds"].shape == (5, 6)
    assert torch.allclose(sched["cm_stds"][:4], 0.8 * sched["r"][:4]) and torch.all(sched["cm_stds"][4] == 0)
    model = _ToyModel()
    z, y = torch.randn(6, 4, 8, 8), torch.arange(6)
    out = rollout(model, z, y, sched, 0.5, generator=torch.Generator().manual_seed(0))
    assert out["latents"].shape == (6, 4, 4, 8, 8) and out["t"].shape == (6, 4)
    # the transition is the consistency kernel: mean = (1 - r) (x - t u(x, t -> 0)), residual std = c r per sample
    x, t, r = out["latents"][:, 1], out["t"][:, 1], out["r"][:, 1]
    u0 = model(x, t, t, y)  # h = t - 0
    mean = (1 - r).view(-1, 1, 1, 1) * (x - t.view(-1, 1, 1, 1) * u0)
    resid = (out["next_latents"][:, 1] - mean) / (0.8 * r).view(-1, 1, 1, 1)
    assert 0.8 < float(resid.std()) < 1.2
    fixed = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="cm_t0", cm_noise_level=0.8)
    assert not torch.allclose(fixed["cm_stds"][:4, None].expand(-1, 6), sched["cm_stds"][:4]), "grids differ from the fixed one"
    sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y,
              "t": out["t"], "r": out["r"], "h": out["h"]}
    perm = torch.tensor([4, 1, 0])
    sub = {k: v[perm] for k, v in sample.items()}
    for j in range(4):
        _, logp, _, std = compute_log_prob(model, sub, j, fixed, 0.5)
        assert torch.allclose(logp, out["log_probs"][perm, j], atol=1e-6)
        assert torch.allclose(std.flatten(), 0.8 * out["r"][perm, j])
    logp.sum().backward()
    assert model.w.grad is not None and torch.isfinite(model.w.grad)
    # the fixed-grid consistency path is untouched
    out_f = rollout(model, z, y, fixed, 0.5, generator=torch.Generator().manual_seed(0))
    assert "t" not in out_f and out_f["log_probs"].shape == (6, 4)


def test_random_nodes_node_min_bounds_interior_times():
    """node_min: interior times uniform on [node_min, 1); the last stochastic transition's re-noising std (cm kernel)
    is therefore >= node_min, and the log-prob reproduction still holds."""
    g = torch.Generator().manual_seed(1)
    sched = random_node_schedule(500, 5, g, "cpu", min_gap=0.01, kernel="cm_t0", node_min=0.05)
    interior = sched["r"][:4]  # [4, B] = t_1..t_4
    assert float(interior.min()) >= 0.05 and float(interior.max()) < 1.0
    assert torch.all(sched["cm_stds"][3] >= 0.05) and torch.all(sched["cm_stds"][4] == 0)
    assert 0.20 < float(sched["r"][3].mean()) < 0.30  # min of 4 uniforms on [.05, 1): mean .05 + .95/5 = .24
    assert torch.all(sched["r"][:-1] - sched["r"][1:] >= 0) and torch.all(sched["r"][4] == 0)
    model = _ToyModel()
    z, y = torch.randn(6, 4, 8, 8), torch.arange(6)
    small = random_node_schedule(6, 5, g, "cpu", min_gap=0.01, kernel="cm_t0", node_min=0.05)
    out = rollout(model, z, y, small, 0.5, generator=torch.Generator().manual_seed(0))
    fixed = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="cm_t0")
    sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y, "t": out["t"], "r": out["r"], "h": out["h"]}
    for j in range(4):
        _, logp, _, _ = compute_log_prob(model, sample, j, fixed, 0.5)
        assert torch.allclose(logp, out["log_probs"][:, j], atol=1e-6)
    unbounded = random_node_schedule(2000, 5, torch.Generator().manual_seed(2), "cpu", min_gap=1e-3, kernel="cm_t0")
    assert float(unbounded["r"][3].min()) < 0.05, "without node_min the last node does reach below 0.05"


def test_one_step_is_plain_meanflow():
    model = _ToyModel()
    z, y = torch.randn(3, 4, 8, 8), torch.arange(3)
    x0 = sample_deterministic(model, z, y, flowmap_schedule(1, device="cpu"))
    ones = torch.ones(3)
    assert torch.allclose(x0, z - model(z, ones, ones, y))


# ---- noise ablations
def test_scheduled_gaussian_removes_only_drift_and_matches_variance():
    a = 0.5
    sched = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="post_flow_gaussian", noise_level=a)
    torch.manual_seed(932)
    x, u, v = (torch.randn(3, 4, 8, 8) for _ in range(3))
    for i in range(4):
        t, r, h = sched["t"][i], sched["r"][i], sched["h"][i]
        control = post_flow_sde_step(u, v, x, t, r, h, a, generator=torch.Generator().manual_seed(i))
        ablation = gaussian_step(u, x, t, r, sched["gaussian_stds"][i], generator=torch.Generator().manual_seed(i))
        torch.testing.assert_close(ablation[3], control[3], rtol=0, atol=0)  # same std
        x_r = x + (r - t) * u
        torch.testing.assert_close(ablation[2], x_r)  # mean = plain flow-map step
        torch.testing.assert_close(control[2] - ablation[2], -h * a**2 / (1 - r) * (x_r + (1 - r) * v))
        torch.testing.assert_close(control[0] - control[2], ablation[0] - ablation[2])  # same noise draw
    assert sched["gaussian_stds"][-1] == 0


def test_constant_std_preserves_total_variance_and_uses_independent_draws():
    varying = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="post_flow_gaussian", noise_level=0.5)
    fixed = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="post_flow_gaussian", noise_level=0.5,
                             gaussian_noise_mode="constant")
    assert torch.equal(fixed["gaussian_stds"][:4], fixed["gaussian_stds"][0].expand(4)) and fixed["gaussian_stds"][-1] == 0
    torch.testing.assert_close(fixed["gaussian_stds"].square().sum(), varying["gaussian_stds"].square().sum())
    override = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="post_flow_gaussian", noise_level=0.5,
                                gaussian_noise_mode="constant", fixed_noise_std=0.25)
    torch.testing.assert_close(override["gaussian_stds"], torch.tensor([0.25] * 4 + [0.0]))
    x, gen = torch.zeros(1, 20000, 1, 1), torch.Generator().manual_seed(121)
    draws = [gaussian_step(x, x, 1.0, 0.5, 0.25, generator=gen)[0].flatten() / 0.25 for _ in range(2)]
    assert abs(torch.corrcoef(torch.stack(draws))[0, 1]) < 0.025
    try:
        flowmap_schedule(5, 0.05, 1.0, "cpu", fixed_noise_std=0.3)
        raise AssertionError("a fixed std without constant mode must be rejected")
    except ValueError:
        pass


def test_gaussian_likelihood_and_gradient_match_independent_normal():
    torch.manual_seed(66)
    x, target = torch.randn(2, 4, 5, 3), torch.randn(2, 4, 5, 3)
    u = torch.randn_like(x, requires_grad=True)
    t, r, std = torch.tensor([1.0, 0.7]), torch.tensor([0.6, 0.3]), torch.tensor([0.3, 0.2])
    _, logp, mean, sigma = gaussian_step(u, x, t, r, std, prev_sample=target)
    torch.testing.assert_close(logp, torch.distributions.Normal(mean, sigma).log_prob(target).mean((1, 2, 3)))
    gradient = torch.autograd.grad(logp.sum(), u)[0]
    torch.testing.assert_close(gradient, (target - mean.detach()) / sigma.square() * (r - t).reshape(2, 1, 1, 1) / 60)
    try:
        gaussian_step(u, x, t, r, 0.0, prev_sample=target)
        raise AssertionError("zero variance must be rejected")
    except ValueError:
        pass


def test_gaussian_rollout_logprob_is_reproduced_with_one_forward_per_transition():
    for mode in ("scheduled", "constant"):
        model = _ToyModel()
        calls = []
        model.register_forward_hook(lambda *_: calls.append(1))
        sched = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="post_flow_gaussian", noise_level=0.5,
                                 gaussian_noise_mode=mode)
        z, y = torch.randn(6, 4, 8, 8), torch.arange(6)
        out = rollout(model, z, y, sched, 0.5, generator=torch.Generator().manual_seed(0))
        assert len(calls) == 5 and out["log_probs"].shape == (6, 4)  # the control needs 9 (self-velocity calls)
        sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y}
        for j in range(4):
            _, logp, mean, std = compute_log_prob(model, sample, j, sched, 0.5)
            assert torch.allclose(logp, out["log_probs"][:, j], atol=1e-6)
            assert torch.allclose(std.flatten(), sched["gaussian_stds"][j].expand(6))
        logp.sum().backward()
        assert torch.isfinite(model.w.grad)


# ---- MeanFlow used as a consistency model (kernel cm_t0)
class _PerfectFlow(torch.nn.Module):
    """u(x_t, t, r) of a point-mass data distribution at `x0`: the straight line from x0 to the noise."""
    in_channels = 4

    def __init__(self, x0):
        super().__init__()
        self.x0 = x0

    def forward(self, x, t, h, y):
        return (x - self.x0) / t.view(-1, 1, 1, 1)


def test_cm_t0_step_matches_consistency_sampling_formula():
    torch.manual_seed(5)
    x, u0, target = torch.randn(3, 4, 8, 8), torch.randn(3, 4, 8, 8, requires_grad=True), torch.randn(3, 4, 8, 8)
    t, r = torch.tensor([1.0, 0.8, 0.5]), torch.tensor([0.7, 0.3, 0.1])
    _, logp, mean, std = cm_t0_step(u0, x, t, r, 1.0, prev_sample=target)
    x0_hat = x - t.view(-1, 1, 1, 1) * u0
    torch.testing.assert_close(mean, (1 - r).view(-1, 1, 1, 1) * x0_hat)
    torch.testing.assert_close(std.flatten(), r)
    torch.testing.assert_close(logp, torch.distributions.Normal(mean, std).log_prob(target).mean((1, 2, 3)))
    assert torch.autograd.grad(logp.sum(), u0)[0].abs().max() > 0
    torch.testing.assert_close(cm_t0_step(u0, x, t, r, 0.5, prev_sample=target)[3].flatten(), 0.5 * r)
    try:
        cm_t0_step(u0, x, t, torch.zeros(3), 1.0, prev_sample=target)
        raise AssertionError("r = 0 must be rejected for log-prob training")
    except ValueError:
        pass


def test_cm_t0_rollout_targets_time_zero_and_reproduces_logprob():
    x0 = torch.randn(1, 4, 8, 8)
    model, calls = _PerfectFlow(x0), []
    model.register_forward_hook(lambda _m, inp, _o: calls.append((inp[1] - inp[2]).abs().max().item()))  # r = t - h
    sched = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="cm_t0")
    z, y = torch.randn(6, 4, 8, 8), torch.arange(6)
    out = rollout(model, z, y, sched, 0.5, generator=torch.Generator().manual_seed(0))
    assert len(calls) == 5 and max(calls) < 1e-6  # one call per transition, every call targets r = 0
    torch.testing.assert_close(out["final"], x0.expand(6, -1, -1, -1))  # a perfect consistency function returns x0
    # every intermediate state is an exact re-noising of x0: x_r = (1 - r) x0 + r eps
    r = sched["r"][:4].view(1, 4, 1, 1, 1)
    eps = (out["next_latents"] - (1 - r) * x0.unsqueeze(1)) / r
    assert abs(float(eps.mean())) < 0.05 and abs(float(eps.std()) - 1) < 0.05
    toy = _ToyModel()
    out = rollout(toy, z, y, sched, 0.5, generator=torch.Generator().manual_seed(0))
    sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y}
    for j in range(4):
        _, logp, _, std = compute_log_prob(toy, sample, j, sched, 0.5)
        assert torch.allclose(logp, out["log_probs"][:, j], atol=1e-6)
        assert torch.allclose(std.flatten(), sched["r"][j].expand(6))
    logp.sum().backward()
    assert torch.isfinite(toy.w.grad)


def test_explicit_nodes():
    s = flowmap_schedule(nodes=[1.0, 0.6, 0.0], device="cpu", kernel="cm_t0")
    assert torch.allclose(s["t"], torch.tensor([1.0, 0.6])) and torch.allclose(s["r"], torch.tensor([0.6, 0.0]))
    assert s["valid"].tolist() == [True, False] and s["kernel"] == "cm_t0" and s["cm_noise_level"] == 1.0


def test_cm_t0_constant_noise_matches_total_variance_and_reproduces_logprob():
    exact = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="cm_t0")
    const = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="cm_t0", gaussian_noise_mode="constant")
    torch.testing.assert_close(exact["cm_stds"], torch.tensor([0.7625, 0.525, 0.2875, 0.05, 0.0]))
    assert torch.equal(const["cm_stds"][:4], const["cm_stds"][0].expand(4)) and const["cm_stds"][-1] == 0
    torch.testing.assert_close(const["cm_stds"].square().sum(), exact["cm_stds"].square().sum())
    fixed = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="cm_t0", gaussian_noise_mode="constant", fixed_noise_std=0.3)
    torch.testing.assert_close(fixed["cm_stds"], torch.tensor([0.3] * 4 + [0.0]))
    toy, z, y = _ToyModel(), torch.randn(6, 4, 8, 8), torch.arange(6)
    a = rollout(toy, z, y, exact, 0.5, generator=torch.Generator().manual_seed(3))
    b = rollout(toy, z, y, const, 0.5, generator=torch.Generator().manual_seed(3))
    # first transition: same mean and same noise draw, only the scale of the noise differs
    torch.testing.assert_close((a["next_latents"][:, 0] - b["next_latents"][:, 0]).std() > 0, torch.tensor(True))
    sample = {"latents": b["latents"], "next_latents": b["next_latents"], "labels": y}
    for j in range(4):
        _, logp, _, std = compute_log_prob(toy, sample, j, const, 0.5)
        assert torch.allclose(logp, b["log_probs"][:, j], atol=1e-6)
        assert torch.allclose(std.flatten(), const["cm_stds"][0].expand(6))


def test_drift_plus_constant_noise_keeps_the_control_mean():
    a = 0.5
    control = flowmap_schedule(5, 0.05, 1.0, "cpu")
    mixed = flowmap_schedule(5, 0.05, 1.0, "cpu", noise_level=a, gaussian_noise_mode="constant")
    const = flowmap_schedule(5, 0.05, 1.0, "cpu", kernel="post_flow_gaussian", noise_level=a, gaussian_noise_mode="constant")
    assert "sde_stds" not in control and torch.equal(mixed["sde_stds"], const["gaussian_stds"])
    torch.manual_seed(7)
    x, u, v = (torch.randn(3, 4, 8, 8) for _ in range(3))
    for i in range(4):
        t, r, h = control["t"][i], control["r"][i], control["h"][i]
        ref = post_flow_sde_step(u, v, x, t, r, h, a, generator=torch.Generator().manual_seed(i))
        new = post_flow_sde_step(u, v, x, t, r, h, a, generator=torch.Generator().manual_seed(i),
                                 std_override=mixed["sde_stds"][i])
        torch.testing.assert_close(new[2], ref[2], rtol=0, atol=0)  # identical drift-corrected mean
        torch.testing.assert_close((new[0] - new[2]) / new[3], (ref[0] - ref[2]) / ref[3])  # same noise draw
        assert torch.allclose(new[3].flatten(), mixed["sde_stds"][i].expand(3))
    toy, z, y = _ToyModel(), torch.randn(6, 4, 8, 8), torch.arange(6)
    out = rollout(toy, z, y, mixed, a, generator=torch.Generator().manual_seed(0))
    sample = {"latents": out["latents"], "next_latents": out["next_latents"], "labels": y}
    for j in range(4):
        _, logp, _, std = compute_log_prob(toy, sample, j, mixed, a)
        assert torch.allclose(logp, out["log_probs"][:, j], atol=1e-6)
        assert torch.allclose(std.flatten(), mixed["sde_stds"][0].expand(6))

