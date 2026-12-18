"""Shared paths and model/feature-extractor loading for MeanFlow diversity GRPO."""
import os
import re
import sys

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEANFLOW_REPO = os.environ.get("MEANFLOW_REPO", os.path.join(_REPO, "third_party", "MeanFlow-PyTorch"))
DEFAULT_CKPT = "checkpoints/meanflow-B4.pth"
DEFAULT_FEATS = "data/inception_feats.pt"
DEFAULT_RUN_ROOT = "runs/teachers"
LATENT_SCALE = 0.18215

if MEANFLOW_REPO not in sys.path:
    sys.path.insert(0, MEANFLOW_REPO)


def output_path(path):
    """Path of an experiment output."""
    return path


def parse_classes(spec):
    """'0-99' / '207,360,387' / '0-9,207' -> sorted list of ints."""
    classes = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            classes.update(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            classes.add(int(part))
    return sorted(classes)


def load_sit(ckpt=DEFAULT_CKPT, model_name="SiT-B/4", resolution=256, num_classes=1000, device="cuda"):
    from models.sit_meanflow import SiT_models

    model = SiT_models[model_name](
        input_size=resolution // 8,
        num_classes=num_classes,
        use_cfg=True,
        encoder_depth=0,
        fused_attn=True,  # no JVP in RL fine-tuning, so SDPA is fine
        qk_norm=False,
    )
    state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
    if "ema" in state_dict:
        state_dict = state_dict["ema"]
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def load_vae(name="ema", device="cuda"):
    from diffusers.models import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{name}").to(device).eval()
    vae.requires_grad_(False)
    return vae


@torch.no_grad()
def decode_latents(vae, latents, batch_size=128):
    """SiT latents -> float images in [0, 1], (B, 3, H, W)."""
    out = []
    for chunk in latents.split(batch_size):
        images = vae.decode(chunk.float() / LATENT_SCALE).sample
        out.append(torch.clamp((images + 1) / 2.0, 0, 1))
    return torch.cat(out)


class InceptionFeatures(torch.nn.Module):
    """FID InceptionV3 pool3 features (2048-d), the phi() of the Diversity Reward for class-conditional models."""

    def __init__(self, device="cuda"):
        super().__init__()
        from pytorch_fid.inception import InceptionV3

        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True, normalize_input=True)
        self.net = self.net.to(device).eval()
        self.net.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images, batch_size=256):
        """images: float in [0, 1], (B, 3, H, W) -> (B, 2048) float32."""
        feats = []
        for chunk in images.split(batch_size):
            feats.append(self.net(chunk.float())[0].flatten(1))
        return torch.cat(feats).float()
