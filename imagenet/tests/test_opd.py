"""CPU checks of the FlowMap-OPD implementation against an analytic affine flow (no network, no GPU).

Run:  bash tests/run_tests.sh

Analytic teacher: reverse-generation velocity v(x, q) = a x. Along a characteristic dX/dq = a X, so
    Phi^{s<-t}(x) = x exp(-a h),   u*(x, s, t) = x (1 - exp(-a h)) / h,   h = t - s,   diagonal u*(x, t, t) = a x.
A "model" here is any callable model(x, t, h, y) in the network's coordinates.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opd_common import F_map, G_call, next_nodes, rollout_states, rollout_states_cm, sample_intervals, u_call, u_jvp, v_call  # noqa: E402
from opd_losses import (check_pairing, cm_map_loss, cm_source_loss, destination_loss, diagnostics, diagonal_loss,  # noqa: E402
                        map_det_loss, map_noisy_loss, source_loss, vc_loss)

A = 0.7


class AffineMeanFlow:
    """Exact average velocity of v(x, q) = a x, callable like the SiT MeanFlow network."""

    def __init__(self, a=A):
        self.a = a

    def __call__(self, x, t, h, y):
        h = h.view(-1, 1, 1, 1)
        # (1 - exp(-a h)) / h, with the h -> 0 limit a
        return x * torch.where(h.abs() < 1e-8, torch.full_like(h, self.a), -torch.special.expm1(-self.a * h) / h)


class PerturbedMeanFlow(AffineMeanFlow):
    """A wrong student: u(x, s, t) = u*(x, s, t) + delta * x, i.e. F is off by -delta h x."""

    def __init__(self, delta=0.1, a=A):
        super().__init__(a)
        self.delta = delta

    def __call__(self, x, t, h, y):
        return super().__call__(x, t, h, y) + self.delta * x


def _batch(n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, 3, 3, generator=g, dtype=torch.float64)
    t = torch.rand(n, generator=g, dtype=torch.float64) * 0.6 + 0.35   # t in [0.35, 0.95]
    s = t * torch.rand(n, generator=g, dtype=torch.float64) * 0.9      # s in [0, 0.9 t)
    y = torch.zeros(n, dtype=torch.long)
    return x, s, t, y


def test_source_identity_jvp_and_fd():
    """u + h (d_t u + J_x u v_hat) = v(x, t) for the exact map, through the (x, s, t) -> (x, t, h) direction map."""
    model = AffineMeanFlow()
    x, s, t, y = _batch()
    vhat = v_call(model, x, t, y)
    assert torch.allclose(vhat, A * x)
    for method, tol in (("jvp", 1e-9), ("fd", 2e-3)):
        u, d = u_jvp(model, x, s, t, y, "source", vhat=vhat, method=method)
        h = (t - s).view(-1, 1, 1, 1)
        assert torch.allclose(u + h * d, A * x, atol=tol), method


def test_destination_identity_jvp_and_fd():
    """u - h d_s u = v(F(x, s, t), s) for the exact map."""
    model = AffineMeanFlow()
    x, s, t, y = _batch()
    for method, tol in (("jvp", 1e-9), ("fd", 2e-3)):
        u, ds_u = u_jvp(model, x, s, t, y, "dest", method=method)
        h = (t - s).view(-1, 1, 1, 1)
        F = F_map(x, s, t, u)
        assert torch.allclose(u - h * ds_u, A * F, atol=tol), method
        assert torch.allclose(F, x * torch.exp(-A * h), atol=1e-9)


def test_fd_boundary_directions_are_inward():
    """At t = 1 the source FD steps backwards; at h < eta the destination FD steps to s - eta."""
    model = AffineMeanFlow()
    x, s, t, y = _batch()
    t1 = torch.ones_like(t)
    u, d = u_jvp(model, x, s, t1, y, "source", vhat=A * x, method="fd", eta=1e-3)
    assert torch.allclose(u + (t1 - s).view(-1, 1, 1, 1) * d, A * x, atol=2e-3)
    s_close = t - 1e-4
    u, ds_u = u_jvp(model, x, s_close, t, y, "dest", method="fd", eta=1e-3)
    assert torch.isfinite(ds_u).all()


def test_routes_vanish_for_exact_student_and_detect_error():
    teacher, student = AffineMeanFlow(), AffineMeanFlow()
    x, s, t, y = _batch()
    for rule in ("stop_correction", "exact"):
        loss, _ = source_loss(student, teacher, x, s, t, y, grad_rule=rule)
        assert loss.abs().max() < 1e-12, ("source", rule)
        loss, _ = destination_loss(student, teacher, x, s, t, y, grad_rule=rule)
        assert loss.abs().max() < 1e-12, ("dest", rule)
    loss, _ = source_loss(student, teacher, x, s, t, y, target="induced")
    assert loss.abs().max() < 1e-12
    loss, _ = map_det_loss(student, teacher, x, s, t, y)
    assert loss.abs().max() < 1e-12
    loss, _ = map_noisy_loss(student, teacher, x, s, t, y, eps=0.01, lam=0.4)
    assert loss.abs().max() < 1e-12
    bad = PerturbedMeanFlow(0.1)
    l_src, _ = source_loss(bad, teacher, x, s, t, y)
    l_dst, _ = destination_loss(bad, teacher, x, s, t, y)
    l_map, info = map_det_loss(bad, teacher, x, s, t, y)
    h = t - s
    # map error is exactly (delta h)^2 mean(x^2)
    assert torch.allclose(info["map_err"], (0.1 * h) ** 2 * x.pow(2).flatten(1).mean(1), atol=1e-12)
    assert (l_src > 0).all() and (l_dst > 0).all() and (l_map > 0).all()


def test_noisy_kernel_matches_flowmap_grpo_post_flow_sde():
    """With eps = h and lam = a the paper's anchored kernel is the post_flow_sde kernel of teacher_grpo/flowmap_policy.py."""
    from flowmap_policy import post_flow_sde_step

    torch.manual_seed(0)
    x = torch.randn(5, 4, 3, 3)
    t, r = torch.full((5,), 0.75), torch.full((5,), 0.5)
    h, a = t - r, 0.5
    u = torch.randn_like(x)
    v = torch.randn_like(x)
    _, _, mean_ref, std_ref = post_flow_sde_step(u, v, x, t, r, h, a)
    y = x - h.view(-1, 1, 1, 1) * u
    c = float(h[0]) * a ** 2
    mean = y - c * (y / (1 - r.view(-1, 1, 1, 1)) + v)
    std = a * math.sqrt(2 * float(h[0]) * float(r[0]) / (1 - float(r[0])))
    assert torch.allclose(mean, mean_ref, atol=1e-6)
    assert abs(std - float(std_ref.flatten()[0])) < 1e-6


def test_noisy_loss_scaled_limit_is_map_l2():
    """nu^2 * KL -> 1/2 ||F_S - F_T||^2 as lam -> 0 (paper Sec. 4.4), raw KL grows."""
    teacher, bad = AffineMeanFlow(), PerturbedMeanFlow(0.1)
    x, s, t, y = _batch()
    s = s.clamp(min=0.05)  # keep every query in the noisy branch
    _, det = map_det_loss(bad, teacher, x, s, t, y)
    prev = None
    for lam in (0.5, 0.1, 0.02):
        loss, _ = map_noisy_loss(bad, teacher, x, s, t, y, eps=0.01, lam=lam, weight_mode="raw_kl")
        nu2 = 2 * 0.01 * lam ** 2 * s / (1 - s)
        scaled = nu2 * loss
        assert torch.allclose(scaled, 0.5 * det["map_err"], rtol=0.15), lam
        if prev is not None:
            assert (loss > prev).all()
        prev = loss
    # unweighted mode is 1/2 ||mu_S - mu_T||^2, independent of the KL weight
    lw, _ = map_noisy_loss(bad, teacher, x, s, t, y, eps=0.01, lam=0.4, weight_mode="unweighted")
    lr, _ = map_noisy_loss(bad, teacher, x, s, t, y, eps=0.01, lam=0.4, weight_mode="raw_kl")
    nu2 = 2 * 0.01 * 0.4 ** 2 * s / (1 - s)
    assert torch.allclose(lw, lr * nu2, rtol=1e-9)


def test_rollout_and_intervals():
    model = AffineMeanFlow()
    g = torch.Generator().manual_seed(1)
    z = torch.randn(3, 4, 3, 3, generator=g, dtype=torch.float64)
    y = torch.zeros(3, dtype=torch.long)
    states, times, final = rollout_states(model, z, y)
    assert states.shape == (3, 4, 4, 3, 3) and times.tolist() == [1.0, 0.75, 0.5, 0.25]
    assert torch.allclose(final, (z * math.exp(-A)).float(), atol=1e-5)  # exact map composes exactly (fp32 rollout)
    states_n, _, final_n = rollout_states(model, z, y, lam=0.3, eps=0.01, generator=g)
    assert not torch.allclose(final_n, final)  # noise entered the interior transitions
    assert torch.allclose(states_n[:, 0], z.float())   # first state is the initial noise in both cases
    T = times.repeat(1000)
    S = sample_intervals(T, p_native=0.5, generator=g)
    assert (S < T).all() and (S >= 0).all()
    native = (S == (T - 0.25)).float().mean()
    assert 0.4 < native < 0.6
    S = sample_intervals(T, p_native=0.5, diag_frac=0.3, generator=g)
    assert 0.2 < (S == T).float().mean() < 0.4


def test_diagnostics_zero_for_exact_models():
    teacher = AffineMeanFlow()
    x, s, t, y = _batch()
    d = diagnostics(teacher, teacher, x, s, t, y)
    assert all(v.abs().max() < 1e-12 for v in d.values()), {k: float(v.max()) for k, v in d.items()}


class TinyNet(torch.nn.Module):
    """A small learnable (x, t, h, y) -> velocity network with the same call signature as SiT MeanFlow."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.l1 = torch.nn.Linear(4 * 3 * 3 + 2, 32)
        self.l2 = torch.nn.Linear(32, 4 * 3 * 3)

    def __call__(self, x, t, h, y):
        inp = torch.cat([x.flatten(1), t[:, None], h[:, None]], 1)
        return self.l2(torch.tanh(self.l1(inp))).view_as(x)


def test_jvp_works_under_no_grad_and_matches_enable_grad():
    """The teacher's induced target and the diagnostics call u_jvp inside torch.no_grad()."""
    net = TinyNet().double()
    x, s, t, y = _batch()
    vhat = x * 0.3
    with torch.enable_grad():
        u1, d1 = u_jvp(net, x, s, t, y, "source", vhat=vhat)
    with torch.no_grad():
        u2, d2 = u_jvp(net, x, s, t, y, "source", vhat=vhat)
        _, ds2 = u_jvp(net, x, s, t, y, "dest")
    assert torch.allclose(u1, u2) and torch.allclose(d1, d2)
    assert not d2.requires_grad and torch.isfinite(ds2).all()


def test_exact_rule_gradient_matches_double_vjp_reference():
    """Backprop through the torch.func.jvp tangent (grad_rule='exact') must equal the gradient obtained with
    torch.autograd.functional.jvp(create_graph=True) (double-vjp) for the same source residual."""
    from torch.autograd.functional import jvp as autograd_jvp

    net, teacher = TinyNet(0).double(), TinyNet(1).double()
    x, s, t, y = _batch()
    h = (t - s).view(-1, 1, 1, 1)
    with torch.no_grad():
        vT = v_call(teacher, x, t, y)
        vhat = v_call(net, x, t, y)

    # (a) implementation path
    loss, _ = source_loss(net, teacher, x, s, t, y, grad_rule="exact")
    grads_a = torch.autograd.grad(loss.sum(), list(net.parameters()))

    # (b) reference: double-vjp JVP in the same (x, t, h) coordinates, then the same residual
    hh = (t - s)
    u_b, d_b = autograd_jvp(lambda x_, t_, h_: net(x_, t_, h_, y), (x, t, hh),
                            (vhat, torch.ones_like(t), torch.ones_like(hh)), create_graph=True)
    resid = u_b + h * d_b - vT
    loss_b = (0.5 * (t - s) ** 2 * resid.pow(2).flatten(1).mean(1)).sum()
    grads_b = torch.autograd.grad(loss_b, list(net.parameters()))
    for ga, gb in zip(grads_a, grads_b):
        assert torch.allclose(ga, gb, atol=1e-11, rtol=1e-9), float((ga - gb).abs().max())
    # and the stop-correction rule gives a DIFFERENT gradient (same forward value)
    loss_sg, _ = source_loss(net, teacher, x, s, t, y, grad_rule="stop_correction")
    assert torch.allclose(loss_sg, loss)
    grads_sg = torch.autograd.grad(loss_sg.sum(), list(net.parameters()))
    assert not all(torch.allclose(ga, gs) for ga, gs in zip(grads_a, grads_sg))


def test_destination_exact_rule_flows_into_teacher_input():
    """grad_rule='exact' for Route II differentiates v_T(y_theta, s) through y_theta; the teacher's own parameters
    receive no gradient in any rule."""
    net, teacher = TinyNet(0).double(), TinyNet(1).double()
    teacher.requires_grad_(False)
    x, s, t, y = _batch()
    for rule in ("stop_correction", "stop_teacher", "exact"):
        loss, _ = destination_loss(net, teacher, x, s, t, y, grad_rule=rule)
        grads = torch.autograd.grad(loss.sum(), list(net.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)
        assert all(p.grad is None for p in teacher.parameters())
    # exact and stop_teacher differ from each other only through the teacher-input term
    l_exact, _ = destination_loss(net, teacher, x, s, t, y, grad_rule="exact")
    l_stop, _ = destination_loss(net, teacher, x, s, t, y, grad_rule="stop_teacher")
    assert torch.allclose(l_exact, l_stop)
    g_exact = torch.autograd.grad(l_exact.sum(), list(net.parameters()))
    g_stop = torch.autograd.grad(l_stop.sum(), list(net.parameters()))
    assert not all(torch.allclose(a, b) for a, b in zip(g_exact, g_stop))


def test_cm_source_vanishes_for_exact_endpoint_map_and_matches_transport_residual():
    """C = d_t G + J_x G v_T is zero for the exact endpoint map G = x exp(-a t); for a wrong map it equals the
    explicit transport residual computed by JVP of G itself (paper eq. cmsourceresidual)."""
    teacher, bad = AffineMeanFlow(), PerturbedMeanFlow(0.1)
    x, s, t, y = _batch()
    loss, info = cm_source_loss(teacher, teacher, x, t, y)
    assert loss.abs().max() < 1e-12 and info["C_cm"].abs().max() < 1e-12
    for rule in ("exact", "stop_correction"):
        loss, info = cm_source_loss(bad, teacher, x, t, y, grad_rule=rule)
        vT = teacher(x, t, torch.zeros_like(t), y)
        G_and_C = torch.func.jvp(lambda x_, t_: G_call(bad, x_, t_, y), (x, t), (vT, torch.ones_like(t)))
        C_ref = G_and_C[1]
        assert torch.allclose(info["C_cm"], C_ref.pow(2).flatten(1).mean(1), atol=1e-10), rule
        assert torch.allclose(loss, 0.5 * t ** 2 * info["C_cm"], atol=1e-12)


def test_cm_map_loss_weights_and_endpoint_regression():
    teacher, bad = AffineMeanFlow(), PerturbedMeanFlow(0.1)
    x, s, t, y = _batch()
    r = torch.tensor([0.75, 0.5, 0.25, 0.0, 0.5, 0.25], dtype=torch.float64)
    loss0, _ = cm_map_loss(teacher, teacher, x, t, r, y)
    assert loss0.abs().max() < 1e-12
    loss, info = cm_map_loss(bad, teacher, x, t, r, y, lam=1.0, weight_mode="raw_kl")
    G_err = (0.1 * t) ** 2 * x.pow(2).flatten(1).mean(1)  # G_bad - G = -0.1 t x
    assert torch.allclose(info["G_err"], G_err, atol=1e-12)
    w = torch.where(r > 0, (1 - r) ** 2 / (2 * r.clamp(min=1e-3) ** 2), torch.full_like(r, 0.5))
    assert torch.allclose(loss, w * G_err, atol=1e-12)
    lu, _ = cm_map_loss(bad, teacher, x, t, r, y, weight_mode="unweighted")
    assert torch.allclose(lu, 0.5 * G_err, atol=1e-12)
    l2, _ = cm_map_loss(bad, teacher, x, t, r, y, lam=2.0)
    assert torch.allclose(l2[r > 0], loss[r > 0] / 4, atol=1e-12) and torch.allclose(l2[r == 0], loss[r == 0])


def test_cm_rollout_and_mask():
    model = AffineMeanFlow()
    g = torch.Generator().manual_seed(1)
    z = torch.randn(3, 4, 3, 3, generator=g, dtype=torch.float64)
    y = torch.zeros(3, dtype=torch.long)
    states, times, final = rollout_states_cm(model, z, y, lam_roll=0.0)
    assert states.shape == (3, 4, 4, 3, 3) and times.tolist() == [1.0, 0.75, 0.5, 0.25]
    # deterministic means: x_r = (1 - r) G(x_t, t) = (1 - r) x_t exp(-a t); the last step returns G
    x = z.float()
    for t, r in ((1.0, 0.75), (0.75, 0.5), (0.5, 0.25)):
        x = (1 - r) * x * math.exp(-A * t)
    assert torch.allclose(final, x * math.exp(-A * 0.25), atol=1e-5)
    _, _, final_n = rollout_states_cm(model, z, y, lam_roll=1.0, generator=g)
    assert not torch.allclose(final_n, final)
    T = times.repeat(2)
    assert next_nodes(T).tolist() == [0.75, 0.5, 0.25, 0.0] * 2
    for fam, route in (("mf", "dest"), ("cm", "source"), ("cm", "map_noisy")):
        check_pairing(fam, route)
    for fam, route in (("cm", "dest"), ("cm", "diagonal")):
        try:
            check_pairing(fam, route)
            raise AssertionError("mask not enforced")
        except ValueError:
            pass


def test_vc_loss_is_diagonal_plus_own_source_consistency():
    """Route vc (paper eq. vc): lambda_c = 0 reproduces the diagonal control; the consistency term vanishes for a
    self-consistent (exact) student even against a different teacher; a perturbed student pays for both terms, and
    the consistency term equals its stopped source residual with the student's own diagonal as target."""
    teacher, student = AffineMeanFlow(A), AffineMeanFlow(0.5)
    x, s, t, y = _batch()
    l0, info0 = vc_loss(student, teacher, x, s, t, y, lambda_c=0.0)
    ld, _ = diagonal_loss(student, teacher, x, t, y)
    assert torch.allclose(l0, ld) and "cons_src" not in info0
    l1, info1 = vc_loss(student, teacher, x, s, t, y, lambda_c=1.0)
    assert info1["cons_src"].abs().max() < 1e-12, "exact student must be self-consistent"
    assert torch.allclose(l1, ld)
    bad = PerturbedMeanFlow(0.1, a=A)
    lb, infob = vc_loss(bad, teacher, x, s, t, y, lambda_c=2.0)
    # u_bad = u* + delta x, v_bad = a x + delta x, d = d_t u + J_x u v_bad: the residual of the exact part vanishes along
    # its own characteristic only when the direction is the exact diagonal, so just check positivity and the split
    assert (infob["cons_src"] > 0).all() and (infob["diag_err"] > 0).all()
    assert torch.allclose(lb, infob["diag_err"] + 2.0 * infob["cons_src"])
    # gradient reaches the student through u and v but not through the detached JVP output (finite here)
    x_req = x.clone().requires_grad_(True)
    lg, _ = vc_loss(bad, teacher, x_req, s, t, y, lambda_c=1.0)
    lg.sum().backward()
    assert torch.isfinite(x_req.grad).all()

