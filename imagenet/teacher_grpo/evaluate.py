"""
Diversity / quality evaluation for MeanFlow SiT (baseline or LoRA fine-tuned).

Metrics follow Miao et al. (CVPR 2024): Precision / Recall (Kynkaanniemi et al., k=3) and FID against held-out
real ImageNet images that do NOT overlap with the reference set, plus the Diversity Reward itself (MMD, GP-MI)
against both the reference set (what RL optimises) and the held-out set (generalisation), and the mean
intra-class pairwise Inception distance (reference-free diversity).
"""
import argparse
import json
import os

import torch
from torchvision.utils import save_image

from common import (DEFAULT_CKPT, DEFAULT_FEATS, InceptionFeatures, decode_latents, load_sit, load_vae,
                    output_path, parse_classes)
from diversity_reward import polynomial_kernel, set_reward
from flowmap_policy import flowmap_schedule, rollout


def _psd_sqrt(mat):
    """Symmetric PSD square root; also returns the smallest eigenvalue before clamping (diagnostic)."""
    w, v = torch.linalg.eigh((mat + mat.T) / 2)
    return (v * w.clamp(min=0).sqrt()) @ v.T, float(w.min())


def fid_from_feats(fg, fr, return_diagnostics=False):
    """tr sqrt(cov_g cov_r) is taken as tr sqrt(S cov_g S) with S = cov_r^(1/2): symmetric PSD, no complex eigenvalues."""
    fg, fr = fg.double(), fr.double()
    mu_g, mu_r = fg.mean(0), fr.mean(0)
    cov_g, cov_r = torch.cov(fg.T), torch.cov(fr.T)
    sqrt_r, min_eig_r = _psd_sqrt(cov_r)
    inner = sqrt_r @ cov_g @ sqrt_r
    w = torch.linalg.eigvalsh((inner + inner.T) / 2)
    fid = float(((mu_g - mu_r) ** 2).sum() + cov_g.trace() + cov_r.trace() - 2 * w.clamp(min=0).sqrt().sum())
    assert fid == fid, "non-finite FID"
    if not return_diagnostics:
        return fid
    legacy = torch.linalg.eigvals(cov_g @ cov_r)  # eigenvalues of the unsymmetrised product
    legacy_fid = float(((mu_g - mu_r) ** 2).sum() + cov_g.trace() + cov_r.trace() - 2 * legacy.real.clamp(min=0).sqrt().sum())
    return fid, {"fid_legacy_eigvals": legacy_fid, "legacy_max_abs_imag": float(legacy.imag.abs().max()),
                 "min_eig_cov_r": min_eig_r, "min_eig_inner": float(w.min())}


def precision_recall(fr, fg, k=3):
    """Improved precision/recall: a sample is covered if it lies inside the k-NN ball of any sample of the other set.
    fr [N, D], fg [M, D] (pooled over classes) or [C, N, D], [C, M, D] (per class, macro-averaged)."""
    fr, fg = fr.double(), fg.double()
    d_rr, d_gg, d_rg = torch.cdist(fr, fr), torch.cdist(fg, fg), torch.cdist(fr, fg)
    rad_r = d_rr.kthvalue(k + 1, dim=-1).values  # +1 skips the zero self-distance
    rad_g = d_gg.kthvalue(k + 1, dim=-1).values
    precision = (d_rg <= rad_r[..., :, None]).any(dim=-2).float().mean()
    recall = (d_rg <= rad_g[..., None, :]).any(dim=-1).float().mean()
    return float(precision), float(recall)


def density_coverage(fr, fg, k=5):
    """Density / Coverage of Naeem et al. (ICML 2020), same arithmetic as the official `prdc.compute_prdc`:
    only the REAL samples' k-NN balls are used (robust to generated outliers), strict '<', k = 5 as recommended."""
    fr, fg = fr.double(), fg.double()
    rad_r = torch.cdist(fr, fr).kthvalue(k + 1, dim=-1).values
    d_rg = torch.cdist(fr, fg)
    density = (d_rg < rad_r[:, None]).sum(dim=0).double().mean() / k
    coverage = (d_rg.min(dim=1).values < rad_r).double().mean()
    return float(density), float(coverage)


def vendi_score(feats):
    """Vendi Score of Friedman & Dieng (TMLR 2023), q = 1, cosine kernel on the embeddings (what the official
    `vendi_score.vendi.score_X(X, normalize=True)` computes). feats [n, D] or [C, n, D] (-> mean over C)."""
    x = torch.nn.functional.normalize(feats.double(), dim=-1)
    w = torch.linalg.eigvalsh(x @ x.transpose(-1, -2) / x.shape[-2]).clamp(min=0)
    entropy = -(w * torch.log(w.clamp(min=1e-300))).sum(-1)  # 0 log 0 := 0
    return float(torch.exp(entropy).mean())


def intra_class_distance(feats):
    """feats [C, n, D] -> mean pairwise L2 distance inside each class, averaged over classes."""
    d = torch.cdist(feats.double(), feats.double())
    n = feats.shape[1]
    return float(d.sum(dim=(1, 2)).mean() / (n * (n - 1)))


@torch.no_grad()
def generate_features(model, vae, inception, classes, per_class, sched, noise_level=0.0, seed=0, batch_size=500,
                      grid_classes=0, grid_per_class=8, correction="v_inst"):
    """Returns Inception features [C, per_class, D] (+ a [grid_classes*grid_per_class, 3, H, W] image grid)."""
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    labels = torch.tensor(classes, device=device).repeat_interleave(per_class)
    z = torch.randn(len(labels), model.in_channels, 32, 32, device=device, generator=gen)
    feats, grid = [], []
    for zb, yb in zip(z.split(batch_size), labels.split(batch_size)):
        images = decode_latents(vae, rollout(model, zb, yb, sched, noise_level, generator=gen,
                                                     correction=correction)["final"])
        feats.append(inception(images))
        grid.append(images.cpu())
    feats = torch.cat(feats).view(len(classes), per_class, -1)
    if grid_classes > 0:
        images = torch.cat(grid).view(len(classes), per_class, *grid[0].shape[1:])
        return feats, images[:grid_classes, :grid_per_class].flatten(0, 1)
    return feats, None


PAPER_REAL_PER_CLASS = 20  # Miao et al. Sec. 5.2: "20 non-overlapped images from each class as the real-image set"


def diversity_metrics(feats_g, bank, classes, real_per_class=PAPER_REAL_PER_CLASS):
    """feats_g [C, n, D] on the bank's device.

    Headline metrics follow Miao et al. Sec. 5.2: the real set is `real_per_class` = 20 training images per class that
    do not overlap with the reward's reference set (2K images for 100 classes) against n = 50 generated images per
    class (5K); FID and improved Precision / Recall (k = 3, Inception pool3 -- the guided-diffusion evaluator's
    convention) are computed on the pooled sets. The held-out images after the first 20 are never used here, so they
    can serve as a validation split for checkpoint selection (`real_slice`).
    """
    ref = bank["ref"][classes].to(feats_g.device)
    held_all = bank["eval"][classes].to(feats_g.device)
    assert int(bank["eval_count"][classes].min()) == held_all.shape[1], "held-out real set is incomplete for some class"
    held = held_all[:, real_per_class] if isinstance(real_per_class, slice) else held_all[:, :real_per_class]
    # pooled: all classes in one k-NN problem (a generated image may be covered by another class's real images);
    # cls: per-class k-NN problems, macro-averaged -- the class-conditional quantity.
    precision, recall = precision_recall(held.flatten(0, 1), feats_g.flatten(0, 1))
    precision_cls, recall_cls = precision_recall(held, feats_g)
    out = {
        "fid": fid_from_feats(feats_g.flatten(0, 1), held.flatten(0, 1)),
        "precision": precision,
        "recall": recall,
        "precision_cls": precision_cls,
        "recall_cls": recall_cls,
        "intra_dist": intra_class_distance(feats_g),
        "intra_dist_real": intra_class_distance(held),
    }
    # supplementary, from the literature (not in Miao et al.): Density / Coverage and the per-class Vendi Score
    out["density"], out["coverage"] = density_coverage(held.flatten(0, 1), feats_g.flatten(0, 1))
    out["vendi"] = vendi_score(feats_g)
    out["vendi_real"] = vendi_score(held_all[:, : feats_g.shape[1]])  # same n per class as the generated sets
    for kind in ("mmd", "mmd_rbf", "gpmi"):  # mmd_rbf at its default bandwidth scale (0.5)
        out[f"reward_{kind}_ref"] = sum(set_reward(g, r, kind) for g, r in zip(feats_g, ref)) / len(classes)
        # against all 50 held-out images so that it stays comparable with the 50-image reference set
        out[f"reward_{kind}_heldout"] = sum(set_reward(g, r, kind) for g, r in zip(feats_g, held_all)) / len(classes)
    # reward_mmd = -mmd_gg + 2 * mmd_gr - const: which term moves tells diversity (gg down) from fidelity (gr up)
    g, r = feats_g.double(), ref.double()
    kgg, n = polynomial_kernel(g, g), g.shape[1]
    out["mmd_gg"] = float(((kgg.sum((1, 2)) - kgg.diagonal(dim1=1, dim2=2).sum(1)) / (n * (n - 1))).mean())
    out["mmd_gr"] = float(polynomial_kernel(g, r).mean())
    return out


@torch.no_grad()
def evaluate(model, vae, inception, bank, classes, per_class, steps_list, terminal_sigma, time_shift, seed=1234,
             grid_path=None, grid_classes=8, real_per_class=PAPER_REAL_PER_CLASS, cm_steps=()):
    """Deterministic MeanFlow samplers ("{n}step"); `cm_steps` adds the multi-step consistency sampler of the cm_t0
    kernel ("{n}step_cm": target time 0, exact re-noising with fresh noise drawn from the fixed evaluation seed)."""
    results = {}
    samplers = [(f"{steps}step", flowmap_schedule(steps, terminal_sigma, time_shift), 0.0) for steps in steps_list]
    samplers += [(f"{steps}step_cm", flowmap_schedule(steps, terminal_sigma, time_shift, kernel="cm_t0"), 1.0)
                 for steps in cm_steps]
    for name, sched, noise_level in samplers:
        feats, grid = generate_features(
            model, vae, inception, classes, per_class, sched, noise_level=noise_level, seed=seed,
            grid_classes=grid_classes if grid_path else 0
        )
        results[name] = diversity_metrics(feats, bank, classes, real_per_class)
        if grid_path and grid is not None:
            save_image(grid, grid_path.replace("{steps}step", name), nrow=8, padding=2)
    return results


def load_policy(ckpt, lora=None, use_ema=True, device="cuda"):
    """Base SiT, optionally with a diversity-GRPO LoRA checkpoint merged in."""
    model = load_sit(ckpt, device=device)
    if lora:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

        state = torch.load(lora, map_location="cpu", weights_only=False)
        model = get_peft_model(model, LoraConfig(**state["lora_config"]))
        set_peft_model_state_dict(model, state["lora"])
        if use_ema and state.get("ema") is not None:
            trainable = [p for p in model.parameters() if p.requires_grad]
            for p, e in zip(trainable, state["ema"], strict=True):
                p.data.copy_(e)
        model = model.merge_and_unload().to(device)
    return model.eval().requires_grad_(False)


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    classes = parse_classes(args.classes)
    bank = torch.load(args.feats, map_location="cuda", weights_only=False)
    model = load_policy(args.ckpt, args.lora, use_ema=not args.raw)
    vae, inception = load_vae(), InceptionFeatures()
    os.makedirs(output_path(args.out_dir), exist_ok=True)

    results = evaluate(
        model, vae, inception, bank, classes, args.per_class, args.steps, args.terminal_sigma, args.time_shift,
        seed=args.seed, grid_path=os.path.join(args.out_dir, f"{args.tag}_{{steps}}step.png"),
    )
    # Stochastic rollouts at several noise levels: how much quality the GRPO exploration kernel costs on this model.
    for a in args.noise_levels:
        sched = flowmap_schedule(args.rollout_steps, args.terminal_sigma, args.time_shift)
        feats, grid = generate_features(model, vae, inception, classes, args.per_class, sched, noise_level=a,
                                        seed=args.seed, grid_classes=8)
        results[f"rollout{args.rollout_steps}step_a{a}"] = diversity_metrics(feats, bank, classes)
        save_image(grid, os.path.join(args.out_dir, f"{args.tag}_rollout_a{a}.png"), nrow=8, padding=2)

    for name, m in results.items():
        print(name, json.dumps({k: round(v, 5) for k, v in m.items()}))
    with open(os.path.join(args.out_dir, f"{args.tag}_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--lora", default=None, help="diversity-GRPO checkpoint (.pt) to merge into the base model")
    parser.add_argument("--raw", action="store_true", help="use raw LoRA weights instead of EMA")
    parser.add_argument("--feats", default=DEFAULT_FEATS)
    parser.add_argument("--classes", default="0-99")
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 5])
    parser.add_argument("--terminal-sigma", type=float, default=0.05)
    parser.add_argument("--time-shift", type=float, default=1.0)
    parser.add_argument("--rollout-steps", type=int, default=5)
    parser.add_argument("--noise-levels", type=float, nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--out-dir", default="runs/teachers/eval")
    main(parser.parse_args())
