"""GPU checks of the three-specialist FlowMap-OPD code on the real FLUX.1-lite MeanFlow model (one H100, ~10 min).
Run from the flux/ directory:  python tests/test_opd_3teacher.py
  T1 adapter switching: teacher_forward(teacher_<task>) == a fresh single-adapter load of that LoRA; the student
     adapter (zero-initialised B) == the base model, and it is restored after every teacher call
  T2 per-task routing (apply_routed) == the per-task full-batch forwards, row by row
  T3 with student := teacher_ocr (weights copied) the diagonal and map_det losses vanish and the source / destination
     residuals equal the teacher's own consistency residuals computed independently
  T4 stopped JVP == finite differences: bf16 (loose) and fp32 central FD (tight), both derivative directions, with
     activation checkpointing switched on (the JVP path must disable it)
  T5 query-interval sampler statistics; T6 the balanced multi-task prompt set"""
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "third_party", "T2I-Distill"))  # vendored MeanFlow model package (`model`), as the trainer does
os.chdir(REPO)
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from peft.tuners.tuners_utils import BaseTunerLayer  # noqa: E402

from config.meanflow_flux_opd import _OPD_3TEACHER_DEFAULTS  # noqa: E402
from flow_grpo.opd import (STUDENT_ADAPTER, _peft, apply_routed, diagonal_loss, directional_derivative, load_teacher_adapters,  # noqa: E402
                           map_det_loss, model_u, per_sample_sq, sample_query_intervals, teacher_adapter_name, teacher_forward)
from model.mmdit_flux import FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1  # noqa: E402

MODEL = os.environ["MEANFLOW_FLUX_MODEL_PATH"]
CKPT = os.environ["MEANFLOW_CHECKPOINT_PATH"]
TASKS = ["ocr", "pickscore", "geneval"]
TARGETS = ["attn.to_k", "attn.to_q", "attn.to_v", "attn.to_out.0", "attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj",
           "attn.to_add_out", "ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2"]
GS = 3.5
dev = "cuda"
failed = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not cond:
        failed.append(name)


def load_base(dtype=torch.bfloat16):
    tr = FluxTransformer2DModelDualTimestepTimestepX1GuidanceX1.from_pretrained(MODEL, subfolder="transformer", low_cpu_mem_usage=False)
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    sd = sd["module"] if isinstance(sd, dict) and "module" in sd else sd
    tr.load_state_dict(sd, strict=False)
    return tr.to(dev, dtype=dtype)


def make_sample(b, g):
    h = w = 32  # 512 px -> 64x64 latent -> 32x32 packed patches
    ids = torch.zeros(h, w, 3)
    ids[..., 1] += torch.arange(h)[:, None]
    ids[..., 2] += torch.arange(w)[None, :]
    return {
        "prompt_embeds": (0.1 * torch.randn(b, 256, 4096, generator=g)).to(dev, torch.bfloat16),
        "pooled_prompt_embeds": (0.5 * torch.randn(b, 768, generator=g)).to(dev, torch.bfloat16),
        "text_ids": torch.zeros(256, 3, device=dev, dtype=torch.bfloat16),
        "image_ids": ids.reshape(h * w, 3).to(dev, torch.bfloat16),
    }


def fwd(tr, sample, x, t, h, dtype=torch.bfloat16):
    with torch.autocast("cuda", dtype=dtype, enabled=dtype == torch.bfloat16), torch.no_grad():
        return model_u(tr, sample, x, t, h, GS).float()


def copy_adapter(peft_tr, src, dst):
    with torch.no_grad():
        for m in _peft(peft_tr).modules():
            if isinstance(m, BaseTunerLayer):
                m.lora_A[dst].weight.copy_(m.lora_A[src].weight)
                m.lora_B[dst].weight.copy_(m.lora_B[src].weight)


def main():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    b = 3
    sample = make_sample(b, g)
    x = torch.randn(b, 1024, 64, generator=g).to(dev, torch.bfloat16)
    t = torch.tensor([1.0, 0.738, 0.319], device=dev)
    h = torch.tensor([0.118, 0.182, 0.319], device=dev)

    base = load_base()
    student = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, init_lora_weights="gaussian", target_modules=TARGETS))
    counts = load_teacher_adapters(student, {k: _OPD_3TEACHER_DEFAULTS[k] for k in TASKS})
    print("teacher params:", counts, flush=True)
    check("T0 all three teachers carry the same parameter count", len(set(counts.values())) == 1, str(counts))
    check("T0 only the student adapter is trainable",
          all((".default." in n) == p.requires_grad for n, p in student.named_parameters() if "lora_" in n))

    # ---- T1 adapter switching vs fresh single-adapter loads; student == base
    out_student = fwd(student, sample, x, t, h)
    outs = {}
    for task in TASKS:
        with teacher_forward(student, teacher_adapter_name(task)):
            outs[task] = fwd(student, sample, x, t, h)
        check(f"T1 student adapter restored after teacher_forward({task})", _peft(student).active_adapter == STUDENT_ADAPTER)
    out_after = fwd(student, sample, x, t, h)
    check("T1 student output identical before/after teacher calls", torch.equal(out_student, out_after))
    ref_base = load_base()
    out_base = fwd(ref_base, sample, x, t, h)
    check("T1 zero-initialised student == base model", torch.allclose(out_student, out_base, atol=2e-2, rtol=0),
          f"max|diff| {(out_student - out_base).abs().max():.2e}")
    for task in TASKS:
        ref = PeftModel.from_pretrained(ref_base, _OPD_3TEACHER_DEFAULTS[task], is_trainable=False)
        out_ref = fwd(ref, sample, x, t, h)
        d = (outs[task] - out_ref).abs().max().item()
        check(f"T1 teacher_forward({task}) == fresh single-adapter load", d <= 2e-2, f"max|diff| {d:.2e}")
        ref = ref.unload() if hasattr(ref, "unload") else ref_base  # strip the adapter to reuse the base
        ref_base = ref
    diff_teachers = min((outs[a] - outs[c]).abs().max().item() for a in TASKS for c in TASKS if a < c)
    check("T1 the three teachers differ from each other", diff_teachers > 1e-3, f"min pairwise max|diff| {diff_teachers:.2e}")
    del ref_base
    torch.cuda.empty_cache()

    # ---- T2 routing: apply_routed must give, row by row, exactly the sub-batch forward under that row's teacher
    def routed_fn(sub):
        return fwd(student, sub, sub["_x"], sub["_t"], sub["_h"])
    full = {**sample, "_x": x, "_t": t, "_h": h, "latents": x}
    for name, ids in (("one sample per task", [0, 1, 2]), ("repeated / unordered tasks", [2, 2, 0])):
        task_ids = torch.tensor(ids, device=dev)
        routed = apply_routed(routed_fn, student, full, task_ids, TASKS)
        ok = True
        for tid in sorted(set(ids)):
            rows = [i for i, v in enumerate(ids) if v == tid]
            sub = {k: (v[rows] if torch.is_tensor(v) and v.shape[0] == b else v) for k, v in full.items()}
            with teacher_forward(student, teacher_adapter_name(TASKS[tid])):
                ref = routed_fn(sub)
            ok = ok and torch.equal(routed[rows], ref)
        check(f"T2 apply_routed == per-task sub-batch forwards, bitwise ({name})", ok)
    rel_full = max(((routed[i] - outs[TASKS[[2, 2, 0][i]]][i]).norm() / outs[TASKS[[2, 2, 0][i]]][i].norm()).item() for i in range(b))
    print(f"   (info) sub-batch vs full-batch forward, bf16 relative error {rel_full:.2e}")

    # ---- T3 loss identities with student := teacher_ocr
    copy_adapter(student, teacher_adapter_name("ocr"), STUDENT_ADAPTER)
    zeros = torch.zeros_like(h)
    with teacher_forward(student, teacher_adapter_name("ocr")):
        v_t = fwd(student, sample, x, t, zeros)
        u_t = fwd(student, sample, x, t, h)
        d_t = directional_derivative(student, sample, x, t, h, (v_t, 1.0, 1.0), GS)
        ds_t = directional_derivative(student, sample, x, t, h, (0.0, 0.0, -1.0), GS)
        psi_t = x.float() - h.view(-1, 1, 1) * u_t
        v_t_at_psi = fwd(student, sample, psi_t.to(x.dtype), t - h, zeros)
    v_s = fwd(student, sample, x, t, zeros)
    u_s = fwd(student, sample, x, t, h)
    layers = [m for m in _peft(student).modules() if isinstance(m, BaseTunerLayer)]
    wdiff = max((m.lora_B[STUDENT_ADAPTER].weight.float() - m.lora_B[teacher_adapter_name("ocr")].weight.float()).abs().max().item() for m in layers)
    print(f"   (info) {len(layers)} LoRA layers; adapter dtypes default={layers[0].lora_A[STUDENT_ADAPTER].weight.dtype} "
          f"teacher_ocr={layers[0].lora_A[teacher_adapter_name('ocr')].weight.dtype}; scaling {layers[0].scaling}; "
          f"max|B_default - B_teacher| after copy {wdiff:.2e}; max|u_s - u_t| {(u_s - u_t).abs().max():.2e}, rel {((u_s - u_t).norm() / u_t.norm()):.2e}")
    rel_v = (diagonal_loss(v_s, v_t) / (v_t ** 2).mean(dim=(1, 2))).max().item()
    check("T3 diagonal loss vanishes for student == teacher (relative < 1e-4, bf16 kernel-choice noise)", rel_v < 1e-4, f"relative {rel_v:.2e}")
    hb = h.view(-1, 1, 1)
    rel_m = (map_det_loss(x.float() - hb * u_s, psi_t) / (0.5 * (psi_t ** 2).mean(dim=(1, 2)))).max().item()
    check("T3 map_det loss vanishes for student == teacher (relative < 1e-4)", rel_m < 1e-4, f"relative {rel_m:.2e}")
    d_s = directional_derivative(student, sample, x, t, h, (v_s, 1.0, 1.0), GS)
    check("T3 JVP output finite and float32", bool(torch.isfinite(d_s).all()) and d_s.dtype == torch.float32, f"|d| {d_s.norm():.3f}")
    r_src = per_sample_sq(u_s, v_t - hb * d_s)            # the route's residual
    r_own = per_sample_sq(u_t + hb * d_t, v_t)            # teacher's own source consistency residual
    check("T3 source residual == teacher's own consistency residual", torch.allclose(r_src, r_own, rtol=1e-3, atol=1e-6),
          f"route {r_src.tolist()} own {r_own.tolist()}")
    ds_s = directional_derivative(student, sample, x, t, h, (0.0, 0.0, -1.0), GS)
    r_dst = per_sample_sq(u_s, v_t_at_psi + hb * ds_s)
    r_own_d = per_sample_sq(u_t - hb * ds_t, v_t_at_psi)
    check("T3 destination residual == teacher's own destination residual", torch.allclose(r_dst, r_own_d, rtol=1e-3, atol=1e-6),
          f"route {r_dst.tolist()} own {r_own_d.tolist()}")
    print(f"   teacher(ocr) self-consistency residuals: source {r_own.tolist()} dest {r_own_d.tolist()}  (u^2 mean {(u_t ** 2).mean():.3f})")

    # ---- T4 JVP vs finite differences (activation checkpointing ON: the JVP path must switch it off)
    _peft(student).enable_gradient_checkpointing() if hasattr(_peft(student), "enable_gradient_checkpointing") else None
    x1, t1, h1 = x[:1], t[1:2], h[1:2]
    s1 = {k: (v[:1] if torch.is_tensor(v) and v.shape[0] == b else v) for k, v in sample.items()}
    v1 = fwd(student, s1, x1, t1, zeros[:1])
    for name, direction in (("source", (v1, 1.0, 1.0)), ("dest", (0.0, 0.0, -1.0))):
        d_jvp = directional_derivative(student, s1, x1, t1, h1, direction, GS, method="jvp")
        d_fd = directional_derivative(student, s1, x1, t1, h1, direction, GS, method="fd", eta=0.05)
        cos = torch.nn.functional.cosine_similarity(d_jvp.flatten(), d_fd.flatten(), dim=0).item()
        check(f"T4 bf16 JVP vs one-sided FD(0.05) [{name}] cosine > 0.8", cos > 0.8, f"cos {cos:.3f}, |d| {d_jvp.norm():.2f} vs {d_fd.norm():.2f}")
    # fp32: whole model in fp32, central differences with a small step
    student.float()
    torch.cuda.empty_cache()
    x32, s32 = x1.float(), {k: (v.float() if torch.is_tensor(v) else v) for k, v in s1.items()}
    v32 = fwd(student, s32, x32, t1, zeros[:1], dtype=torch.float32)
    for name, direction in (("source", (v32, 1.0, 1.0)), ("dest", (0.0, 0.0, -1.0))):
        d_jvp = directional_derivative(student, s32, x32, t1, h1, direction, GS, method="jvp")
        tx, tt, th = direction
        tx = tx if torch.is_tensor(tx) else torch.full_like(x32, float(tx))
        eta = 1e-3
        with torch.no_grad():
            up = fwd(student, s32, x32 + eta * tx, t1 + eta * tt, h1 + eta * th, dtype=torch.float32)
            dn = fwd(student, s32, x32 - eta * tx, t1 - eta * tt, h1 - eta * th, dtype=torch.float32)
        d_cfd = (up - dn) / (2 * eta)
        rel = ((d_jvp - d_cfd).norm() / d_cfd.norm()).item()
        check(f"T4 fp32 JVP vs central FD(1e-3) [{name}] rel. err < 2e-2", rel < 2e-2, f"rel {rel:.2e}, |d| {d_cfd.norm():.3f}")

    # ---- T5 / T6 (CPU)
    tt = torch.full((20000,), 0.7)
    hh = sample_query_intervals(tt, torch.full_like(tt, 0.2), 0.75, 0.5, generator=torch.Generator().manual_seed(1))
    frac0 = (hh == 0).float().mean().item(); frac_nat = (hh == 0.2).float().mean().item()
    check("T5 interval sampler: 75% anchors, half of the rest native, rest uniform in (0, t)",
          abs(frac0 - 0.75) < 0.02 and abs(frac_nat - 0.125) < 0.02 and bool((hh <= tt).all()), f"h=0 {frac0:.3f}, native {frac_nat:.3f}, max h {hh.max():.3f}")
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from train_meanflow_flux_opd import MultiTaskPromptDataset  # noqa: E402
    ds = MultiTaskPromptDataset({"ocr": ("text", "dataset/ocr"), "pickscore": ("text", "dataset/pickscore"), "geneval": ("geneval", "dataset/geneval")}, "train", seed=0)
    item = ds[len(ds) - 1]
    check("T6 multi-task set balanced 1:1:1 with task metadata", len(set(ds.counts.values())) == 1 and item["metadata"]["task"] == "geneval"
          and "include" in item["metadata"] and ds[0]["metadata"]["task"] == "ocr", f"counts {ds.counts}")
    print(f"\n{len(failed)} failed" + (": " + ", ".join(failed) if failed else ""), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
