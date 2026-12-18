"""
Diversity Reward of Miao et al., "Training Diffusion Models Towards Diverse Image Generation with
Reinforcement Learning" (CVPR 2024).

Set-level rewards on features Z_g (M generated) vs Z_r (N reference):
  * MMD   (Eq. 11): negative unbiased MMD^2 with a polynomial kernel.
  * GP-MI (Eq. 16): ln|Cov(Z_g,Z_g)| - ln|Cov(Z_gr,Z_gr)| with an RBF kernel.
Individual rewards (Eq. 18) are the marginal utility  r(X_g) - r(X_g \\ {x_m}).

All math runs in float64.
"""
import torch


def polynomial_kernel(x, y, degree=3, gamma=None, coef0=1.0):
    """KID-style polynomial kernel (x.y / d + 1)^3 on Inception features."""
    if gamma is None:
        gamma = 1.0 / x.shape[-1]
    return (x @ y.transpose(-1, -2) * gamma + coef0) ** degree


def rbf_kernel(x, y, sigma2):
    return torch.exp(-torch.cdist(x, y) ** 2 / (2.0 * sigma2))


def median_sq_dist(z):
    d2 = torch.cdist(z, z) ** 2
    iu = torch.triu_indices(z.shape[0], z.shape[0], offset=1, device=z.device)
    return d2[iu[0], iu[1]].median()


# ----------------------------------------------------------------------------- MMD

DEFAULT_RBF_SCALE = 0.5  # single source for the trainer, evaluate.py and selection_test.py


def rbf_kernel_fn(zr, scale):
    """RBF kernel whose bandwidth is tied to the reference set: sigma^2 = scale * median squared distance."""
    sigma2 = scale * median_sq_dist(zr.double())
    return lambda x, y: rbf_kernel(x, y, sigma2)


def mmd_reward(zg, zr, kernel=polynomial_kernel):
    """Eq. 11 (negative unbiased MMD^2). The paper uses the polynomial kernel."""
    zg, zr = zg.double(), zr.double()
    m, n = zg.shape[0], zr.shape[0]
    kgg, krr, kgr = kernel(zg, zg), kernel(zr, zr), kernel(zg, zr)
    gg = (kgg.sum() - kgg.diagonal().sum()) / (m * (m - 1))
    rr = (krr.sum() - krr.diagonal().sum()) / (n * (n - 1))
    return -gg - rr + 2.0 * kgr.mean()


def mmd_individual_rewards(zg, zr, kernel=polynomial_kernel):
    """Eq. 18 for MMD in closed form. Returns (individual [M], set reward scalar)."""
    zg, zr = zg.double(), zr.double()
    m, n = zg.shape[0], zr.shape[0]
    assert m >= 3, "leave-one-out MMD needs at least 3 generated images"
    kgg, krr, kgr = kernel(zg, zg), kernel(zr, zr), kernel(zg, zr)
    row_off = kgg.sum(1) - kgg.diagonal()  # sum_{j != m} K(g_m, g_j)
    s_off = row_off.sum()
    c_row = kgr.sum(1)
    c_all = c_row.sum()
    rr = (krr.sum() - krr.diagonal().sum()) / (n * (n - 1))

    full = -s_off / (m * (m - 1)) + 2.0 * c_all / (m * n) - rr
    loo = -(s_off - 2.0 * row_off) / ((m - 1) * (m - 2)) + 2.0 * (c_all - c_row) / ((m - 1) * n) - rr
    return full - loo, full


# ----------------------------------------------------------------------------- GP-MI

def _gpmi_from_kernels(kgg, kall, jitter):
    eye_g = torch.eye(kgg.shape[-1], dtype=kgg.dtype, device=kgg.device)
    eye_a = torch.eye(kall.shape[-1], dtype=kall.dtype, device=kall.device)
    return torch.logdet(kgg + jitter * eye_g) - torch.logdet(kall + jitter * eye_a)


def gpmi_reward(zg, zr, sigma2=None, jitter=1e-3):
    """Eq. 16. sigma2 defaults to the median squared distance inside the reference set."""
    zg, zr = zg.double(), zr.double()
    if sigma2 is None:
        sigma2 = median_sq_dist(zr)
    zall = torch.cat([zg, zr])
    return _gpmi_from_kernels(rbf_kernel(zg, zg, sigma2), rbf_kernel(zall, zall, sigma2), jitter)


def gpmi_individual_rewards(zg, zr, sigma2=None, jitter=1e-3):
    """Eq. 18 for GP-MI. Returns (individual [M], set reward scalar)."""
    zg, zr = zg.double(), zr.double()
    m = zg.shape[0]
    assert m >= 2
    if sigma2 is None:
        sigma2 = median_sq_dist(zr)
    zall = torch.cat([zg, zr])
    kall = rbf_kernel(zall, zall, sigma2)
    full = _gpmi_from_kernels(kall[:m, :m], kall, jitter)

    total = kall.shape[0]
    idx = torch.arange(total, device=zg.device)
    keep = torch.stack([idx[idx != i] for i in range(m)])  # [M, total-1], drop generated sample i
    kall_loo = kall[keep[:, :, None], keep[:, None, :]]  # [M, total-1, total-1]
    kgg_loo = kall_loo[:, : m - 1, : m - 1]
    loo = _gpmi_from_kernels(kgg_loo, kall_loo, jitter)
    return full - loo, full


# ----------------------------------------------------------------------------- dispatch

def _individual_fn(kind, zr, rbf_scale):
    if kind == "mmd_rbf":  # Eq. 11 with a local kernel instead of the paper's polynomial one
        kernel = rbf_kernel_fn(zr, rbf_scale)
        return lambda g, r: mmd_individual_rewards(g, r, kernel)
    return {"mmd": mmd_individual_rewards, "gpmi": gpmi_individual_rewards}[kind]


def individual_rewards(zg, zr, kind="mmd", set_size=None, generator=None, rbf_scale=DEFAULT_RBF_SCALE):
    """
    Per-image diversity rewards for one condition.

    zg: [K, D] features of the K images generated for this class, zr: [N, D] reference features.
    set_size: if given (and < K), the group is randomly partitioned into sets of `set_size` images and the
      reward is evaluated per set (the paper uses M = 5); otherwise the whole group is one set X_g.
    Returns (individual [K] float32, mean set reward float).
    """
    fn = _individual_fn(kind, zr, rbf_scale)
    k = zg.shape[0]
    if set_size is None or set_size >= k:
        ind, full = fn(zg, zr)
        return ind.float(), float(full)
    assert k % set_size == 0, "group size must be divisible by the reward set size"
    perm = torch.randperm(k, device=zg.device, generator=generator)
    out = torch.empty(k, dtype=torch.float64, device=zg.device)
    fulls = []
    for part in perm.split(set_size):
        ind, full = fn(zg[part], zr)
        out[part] = ind
        fulls.append(float(full))
    return out.float(), sum(fulls) / len(fulls)


def set_reward(zg, zr, kind="mmd", rbf_scale=DEFAULT_RBF_SCALE):
    if kind == "mmd_rbf":
        return float(mmd_reward(zg, zr, rbf_kernel_fn(zr, rbf_scale)))
    return float({"mmd": mmd_reward, "gpmi": gpmi_reward}[kind](zg, zr))
