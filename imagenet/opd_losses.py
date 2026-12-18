"""
The optimisation kernels of FlowMap-OPD (paper Sec. 4 and Sec. 6) as per-sample losses on detached source queries
(x, t) with intervals s < t, plus the mechanism diagnostics of Sec. 7.

All squared norms are MEANS over the latent dimension (paper Sec. 6: "optimizer losses may divide all squared norms by
latent dimension"; analytic KL values use sums). Weights:
  * source / destination / deterministic map: the map-unit weight w = h^2 / 2 (Sec. 6 'Sampling and weighting'), so
    all three deterministic routes measure a squared displacement; `weight_mode="unit"` is the unweighted ablation;
  * noisy map: the Gaussian-KL weight 1 / (2 nu_s^2) of eq. (kl) (`raw_kl`), its unit-mean normalisation, or the
    unweighted mean error (Sec. 7 'Ablations that determine the claim');
  * diagonal-only control: unit weight.
"""
import torch

from opd_common import CALLS, F_map, G_call, _b, _b4, u_call, u_jvp, v_call  # noqa: F401

ROUTES = ("source", "dest", "map_det", "map_noisy", "diagonal", "vc")
FAMILIES = ("mf", "cm")
# paper eq. (mask): rows MeanFlow / sCM, columns source / destination / map (+ the diagonal-only control, MeanFlow only)
MASK = {("mf", "source"): 1, ("mf", "dest"): 1, ("mf", "map_det"): 1, ("mf", "map_noisy"): 1, ("mf", "diagonal"): 1,
        ("mf", "vc"): 1,
        ("cm", "source"): 1, ("cm", "dest"): 0, ("cm", "map_det"): 1, ("cm", "map_noisy"): 1, ("cm", "diagonal"): 0,
        ("cm", "vc"): 0}


def check_pairing(family, route):
    """Algorithm 1, line 1: reject an unavailable (row, column) pairing instead of substituting another loss."""
    if MASK.get((family, route), 0) != 1:
        raise ValueError(f"pairing ({family}, {route}) is not available: A_{{{family},{route}}} = 0 in the paper's mask "
                         "(a fixed-endpoint sCM has no learned destination-time argument; the diagonal control is MeanFlow-only)")


def sq(x):
    """Per-sample mean squared norm (keeps the input dtype: fp32 in training, fp64 in the tests)."""
    return x.pow(2).flatten(1).mean(1)


def _weight(h, mode):
    if mode == "map_unit":
        return 0.5 * h ** 2
    if mode == "unit":
        return torch.ones_like(h)
    raise ValueError(mode)


# --------------------------------------------------------------------------------------------- Route I
def source_loss(student, teacher, x, s, t, y, *, grad_rule="stop_correction", target="direct", direction="student",
                deriv="jvp", fd_eta=1e-3, weight_mode="map_unit"):
    """Source-velocity OPD (eqs. source, source-loss, sgsrc).
        d = d_t u + J_x u b,   V^src = u + h d,   R_src = V^src - v_T(x, t).
    direction: "student" -> b = v_hat_theta(x, t) (self-induced, the proposed route);
               "teacher" -> b = v_T(x, t)         (teacher-directed Eulerian control).
    target:    "direct"  -> v_T = u_T(x, t, t)    (teacher diagonal);
               "induced" -> V_T^src = u_T + h (d_t u_T + J_x u_T v_hat_T), the teacher's own induced predictor.
    grad_rule: "stop_correction" -> ||u - sg[v_T - h d]||^2 (eq. sgsrc, MeanFlow-style target);
               "exact"           -> ||u + h d - v_T||^2 differentiated through d as well.
    """
    h = _b(t, x) - _b(s, x)
    hh = _b4(h, x)
    with torch.no_grad():
        vT_diag = v_call(teacher, x, t, y, "teacher")
        b = v_call(student, x, t, y, "student") if direction == "student" else vT_diag
        if target == "direct":
            vT = vT_diag
        elif target == "induced":
            uT, dT = u_jvp(teacher, x, s, t, y, "source", vhat=vT_diag, method=deriv, eta=fd_eta, who="teacher")
            vT = uT + hh * dT
        else:
            raise ValueError(target)
    u, d = u_jvp(student, x, s, t, y, "source", vhat=b, method=deriv, eta=fd_eta, who="student")
    if grad_rule == "stop_correction":
        resid = u - (vT - hh * d).detach()
    elif grad_rule == "exact":
        resid = u + hh * d - vT
    else:
        raise ValueError(grad_rule)
    r2 = sq(resid)
    return _weight(h, weight_mode) * r2, {"resid_src": r2.detach()}


# --------------------------------------------------------------------------------------------- Route II
def destination_loss(student, teacher, x, s, t, y, *, grad_rule="stop_correction", query="student", deriv="jvp",
                     fd_eta=1e-3, weight_mode="map_unit"):
    """Destination-velocity OPD (eqs. dest, dest-loss, sgdst).
        y_theta = F_theta(x, s, t),   V^dst = u - h d_s u,   R_dst = V^dst - v_T(y_theta, s).
    query: "student" -> teacher diagonal at the STUDENT's predicted arrival y_theta (the proposed route);
           "teacher" -> at the teacher's own destination F_T(x, s, t) (the 'critical destination ablation').
    grad_rule: "stop_correction" -> ||u - sg[v_T(y_theta, s) + h d_s u]||^2 (eq. sgdst);
               "stop_teacher"    -> keeps the parameter dependence of d_s u, detaches the teacher query;
               "exact"           -> also differentiates v_T(y_theta, s) through its input (teacher stays frozen).
    """
    h = _b(t, x) - _b(s, x)
    hh = _b4(h, x)
    u, ds_u = u_jvp(student, x, s, t, y, "dest", method=deriv, eta=fd_eta, who="student")
    y_s = F_map(x, s, t, u)
    if query == "teacher":
        with torch.no_grad():
            y_q = F_map(x, s, t, u_call(teacher, x, s, t, y, "teacher"))
    elif query == "student":
        y_q = y_s
    else:
        raise ValueError(query)
    if grad_rule == "exact":
        vT = v_call(teacher, y_q, s, y, "teacher")
        resid = u - hh * ds_u - vT
    else:
        with torch.no_grad():
            vT = v_call(teacher, y_q.detach(), s, y, "teacher")
        if grad_rule == "stop_correction":
            resid = u - (vT + hh * ds_u).detach()
        elif grad_rule == "stop_teacher":
            resid = u - hh * ds_u - vT
        else:
            raise ValueError(grad_rule)
    r2 = sq(resid)
    return _weight(h, weight_mode) * r2, {"resid_dst": r2.detach()}


# --------------------------------------------------------------------------------------------- Route III
def map_det_loss(student, teacher, x, s, t, y):
    """Deterministic finite-map OPD (eq. detmap): 1/2 ||F_theta - F_T||^2 = h^2/2 ||u_theta - u_T||^2 (same
    average-velocity parameterisation on both sides; also the direct on-policy map-regression baseline)."""
    h = _b(t, x) - _b(s, x)
    u = u_call(student, x, s, t, y, "student")
    with torch.no_grad():
        uT = u_call(teacher, x, s, t, y, "teacher")
    e2 = sq(u - uT)
    return 0.5 * h ** 2 * e2, {"map_err": (h ** 2 * e2).detach()}


def map_noisy_loss(student, teacher, x, s, t, y, *, eps=0.01, lam=0.4, weight_mode="raw_kl", corr_grad="detached"):
    """Noisy finite-map OPD with the anchored kernel (eqs. asfmc, kl, expandedkl):
        y_i = F_i(x, s, t),  mu_i = y_i - eps lam^2 [y_i / (1 - s) + v_i(y_i, s)],  nu_s^2 = 2 eps lam^2 s / (1 - s),
        KL(K_S || K_T) = ||mu_S - mu_T||^2 / (2 nu_s^2),   v_S = v_hat_theta at y_S,   v_T at y_T (each model's OWN
    destination, paper Sec. 4.3). Queries with s <= eps -- including the deterministic data endpoint s = 0 -- use the
    deterministic surrogate eq. (detmap) instead (Sec. 4.4: the last step is supervised separately).
    weight_mode: raw_kl | unit_mean (same shape, batch-mean 1) | unweighted (1/2 ||mu_S - mu_T||^2).
    corr_grad: "detached" -> sg on the student's velocity correction; "full" -> differentiate v_hat_theta(F_theta)
    through both its parameters and its input (spatial Jacobian action, Sec. 6)."""
    s_, t_ = _b(s, x), _b(t, x)
    h = t_ - s_
    u = u_call(student, x, s, t, y, "student")
    yS = F_map(x, s, t, u)
    with torch.no_grad():
        uT = u_call(teacher, x, s, t, y, "teacher")
        yT = F_map(x, s, t, uT)
    e2 = sq(u - uT)
    loss = 0.5 * h ** 2 * e2
    info = {"map_err": (h ** 2 * e2).detach()}
    noisy = s_ > eps
    if bool(noisy.any()):
        with torch.no_grad():
            vT = v_call(teacher, yT, s, y, "teacher")
        if corr_grad == "full":
            vS = v_call(student, yS, s, y, "student")
        elif corr_grad == "detached":
            with torch.no_grad():
                vS = v_call(student, yS.detach(), s, y, "student")
        else:
            raise ValueError(corr_grad)
        c = eps * lam ** 2
        s_safe = s_.clamp(min=eps, max=1 - 1e-6)  # only used where `noisy`; keeps the unselected branch finite
        one_m = _b4(1 - s_safe, x)
        muS = yS - c * (yS / one_m + vS)
        muT = yT - c * (yT / one_m + vT)
        nu2 = 2 * c * s_safe / (1 - s_safe)
        d2 = sq(muS - muT)
        w_kl = 1 / (2 * nu2)
        if weight_mode == "raw_kl":
            w = w_kl
        elif weight_mode == "unit_mean":
            w = w_kl / w_kl[noisy].mean()
        elif weight_mode == "unweighted":
            w = torch.full_like(nu2, 0.5)
        else:
            raise ValueError(weight_mode)
        loss = torch.where(noisy, w * d2, loss)
        info["kl_noisy"] = torch.where(noisy, w_kl * d2, torch.zeros_like(d2)).detach()
        info["mean_err"] = torch.where(noisy, d2, torch.zeros_like(d2)).detach()
    return loss, info


# --------------------------------------------------------------------------------------------- sCM row
def cm_source_loss(student, teacher, x, t, y, *, grad_rule="exact", deriv="jvp", fd_eta=1e-3, weight_mode="map_unit"):
    """sCM source cell (eqs. cmsourceresidual, cmsource, cmsourcesg) for the fixed-endpoint instance G = x - t u(x,t,0):
        C = d_t G + J_x G v_T = v_T - [ubar + t (d_t ubar + J_x ubar v_T)],   ubar(x, t) = u(x, t, 0),
    i.e. the MeanFlow source interface at s = 0 with the TEACHER velocity as the characteristic direction (the paper's
    teacher-guided closure; JVP of G in direction (v_T, 1)). grad_rule "exact" = the paper's default endpoint-tangent
    residual (differentiated through the tangent, direction fixed); "stop_correction" = eq. cmsourcesg.
    Weight: map-unit t^2 / 2 (the endpoint map has length t) or 1."""
    s0 = torch.zeros_like(_b(t, x))
    loss, info = source_loss(student, teacher, x, s0, t, y, grad_rule=grad_rule, target="direct", direction="teacher",
                             deriv=deriv, fd_eta=fd_eta, weight_mode=weight_mode)
    return loss, {"C_cm": info["resid_src"]}


def cm_map_loss(student, teacher, x, t, r, y, *, lam=1.0, weight_mode="raw_kl"):
    """sCM map cell: endpoint-anchor kernels N(alpha_r G_i(x,t), lam^2 beta_r^2 I) with alpha_r = 1 - r, beta_r = r
    (eqs. cmmapkernel, cmmapkl): KL = (1-r)^2 / (2 lam^2 r^2) ||G_theta - G_T||^2 for the next behaviour time r > 0;
    the final data step (r = 0) compares the endpoints directly, 1/2 ||G_theta - G_T||^2.
    weight_mode: raw_kl | unit_mean | unweighted (= endpoint regression 1/2 ||G_theta - G_T||^2 at every r)."""
    r_ = _b(r, x)
    G = G_call(student, x, t, y, "student")
    with torch.no_grad():
        GT = G_call(teacher, x, t, y, "teacher")
    e2 = sq(G - GT)
    noisy = r_ > 0
    r_safe = r_.clamp(min=1e-3)
    w_kl = (1 - r_safe) ** 2 / (2 * lam ** 2 * r_safe ** 2)
    if weight_mode == "raw_kl":
        w = w_kl
    elif weight_mode == "unit_mean":
        w = w_kl / w_kl[noisy].mean() if bool(noisy.any()) else w_kl
    elif weight_mode == "unweighted":
        w = torch.full_like(w_kl, 0.5)
    else:
        raise ValueError(weight_mode)
    w = torch.where(noisy, w, torch.full_like(w, 0.5))
    return w * e2, {"G_err": e2.detach(), "kl_cm": torch.where(noisy, w_kl * e2, torch.zeros_like(e2)).detach()}


# --------------------------------------------------------------------------------------------- control
def diagonal_loss(student, teacher, x, t, y):
    """Diagonal-only velocity regression at the visited states: ||v_hat_theta(x, t) - v_T(x, t)||^2."""
    v = v_call(student, x, t, y, "student")
    with torch.no_grad():
        vT = v_call(teacher, x, t, y, "teacher")
    e2 = sq(v - vT)
    return e2, {"diag_err": e2.detach()}


def vc_loss(student, teacher, x, s, t, y, *, lambda_c=0.0, w_v=1.0, deriv="jvp", fd_eta=1e-3):
    """Direct velocity supervision with flow--velocity consistency (eq. vc with the source residual
    and the stopped JVP of eq. stoppedcons):
        w_v ||v_theta(x, t) - v_T(x, t)||^2  +  lambda_c ||u_theta(x, s, t) + h sg[d_t u + J_x u v_theta] - v_theta(x, t)||^2.
    The velocity term is the teacher-velocity kernel KL up to the fixed weight w_v (unit here, reported as such); the
    consistency term is the student's OWN source residual on the interval (s, t) -- no teacher inside -- with the whole
    JVP output detached while u_theta and v_theta stay differentiable. lambda_c = 0 is velocity-only supervision (the
    diagonal control)."""
    v = v_call(student, x, t, y, "student")
    with torch.no_grad():
        vT = v_call(teacher, x, t, y, "teacher")
    e2 = sq(v - vT)
    loss = w_v * e2
    info = {"diag_err": e2.detach()}
    if lambda_c > 0:
        h = _b(t, x) - _b(s, x)
        u, d = u_jvp(student, x, s, t, y, "source", vhat=v.detach(), method=deriv, eta=fd_eta, who="student")
        c2 = sq(u + _b4(h, x) * d.detach() - v)
        loss = loss + lambda_c * c2
        info["cons_src"] = c2.detach()
    return loss, info


def route_loss(route, student, teacher, x, s, t, y, args, r=None):
    family = getattr(args, "family", "mf")
    check_pairing(family, route)
    if family == "cm":
        if route == "source":
            return cm_source_loss(student, teacher, x, t, y, grad_rule=args.grad_rule, deriv=args.deriv,
                                  fd_eta=args.fd_eta, weight_mode=args.weight_mode)
        return cm_map_loss(student, teacher, x, t, r, y, lam=args.lam,
                           weight_mode=args.noisy_weight if route == "map_noisy" else "unweighted")
    if route == "source":
        return source_loss(student, teacher, x, s, t, y, grad_rule=args.grad_rule, target=args.source_target,
                           direction=args.source_direction, deriv=args.deriv, fd_eta=args.fd_eta,
                           weight_mode=args.weight_mode)
    if route == "dest":
        return destination_loss(student, teacher, x, s, t, y, grad_rule=args.grad_rule, query=args.dest_query,
                                deriv=args.deriv, fd_eta=args.fd_eta, weight_mode=args.weight_mode)
    if route == "map_det":
        return map_det_loss(student, teacher, x, s, t, y)
    if route == "map_noisy":
        return map_noisy_loss(student, teacher, x, s, t, y, eps=args.anchor_eps, lam=args.lam,
                              weight_mode=args.noisy_weight, corr_grad=args.corr_grad)
    if route == "vc":
        return vc_loss(student, teacher, x, s, t, y, lambda_c=args.lambda_c, deriv=args.deriv, fd_eta=args.fd_eta)
    if route == "diagonal":
        return diagonal_loss(student, teacher, x, t, y)
    raise ValueError(route)


# --------------------------------------------------------------------------------------------- diagnostics
def diagnostics(student, teacher, x, s, t, y, deriv="jvp", fd_eta=1e-3):
    """Mechanism measurements (paper Sec. 7) on detached queries, per sample:
        R_src, R_dst   student residuals with direct teacher targets (self-induced direction, student destination)
        diag_err       ||v_hat_theta - v_T||^2 at (x, t)
        map_err        ||F_theta - F_T||^2
        T_R_src        the TEACHER's own source defect  ||u_T + h (d_t u_T + J_x u_T v_hat_T) - v_T||^2
        T_R_dst        the teacher's own destination defect ||u_T - h d_s u_T - v_T(F_T, s)||^2
        C_cm, G_err, T_C_cm   the sCM-row analogues at s = 0 (endpoint transport residual with the teacher direction,
                       endpoint map error, the teacher's own endpoint defect); these do not depend on s
    (A learned teacher's map need not integrate its own diagonal.)"""
    with torch.no_grad():  # forward-mode AD (torch.func.jvp) does not need the reverse graph (tests/test_opd.py)
        x = x.detach()
        h = _b(t, x) - _b(s, x)
        hh = _b4(h, x)
        vT = v_call(teacher, x, t, y).detach()
        vS = v_call(student, x, t, y).detach()
        u, d = u_jvp(student, x, s, t, y, "source", vhat=vS, method=deriv, eta=fd_eta)
        _, dsu = u_jvp(student, x, s, t, y, "dest", method=deriv, eta=fd_eta)
        u, d, dsu = u.detach(), d.detach(), dsu.detach()
        yS = F_map(x, s, t, u)
        uT, dT = u_jvp(teacher, x, s, t, y, "source", vhat=vT, method=deriv, eta=fd_eta)
        _, dsuT = u_jvp(teacher, x, s, t, y, "dest", method=deriv, eta=fd_eta)
        uT, dT, dsuT = uT.detach(), dT.detach(), dsuT.detach()
        yT = F_map(x, s, t, uT)
        s0 = torch.zeros_like(_b(t, x))
        tt = _b4(t, x)
        u0, d0 = u_jvp(student, x, s0, t, y, "source", vhat=vT, method=deriv, eta=fd_eta)
        uT0, dT0 = u_jvp(teacher, x, s0, t, y, "source", vhat=vT, method=deriv, eta=fd_eta)
        G, GT = F_map(x, s0, t, u0.detach()), F_map(x, s0, t, uT0.detach())
        out = {
            "C_cm": sq(vT - (u0.detach() + tt * d0.detach())),      # student endpoint transport residual (teacher direction)
            "G_err": sq(G - GT),                                     # endpoint map error
            "T_C_cm": sq(vT - (uT0.detach() + tt * dT0.detach())),  # the teacher's own endpoint defect
            "R_src": sq(u + hh * d - vT),
            "R_dst": sq(u - hh * dsu - v_call(teacher, yS, s, y).detach()),
            "diag_err": sq(vS - vT),
            "map_err": sq(yS - yT),
            "T_R_src": sq(uT + hh * dT - vT),
            "T_R_dst": sq(uT - hh * dsuT - v_call(teacher, yT, s, y).detach()),
        }
    return {k: v.detach() for k, v in out.items()}
