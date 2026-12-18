"""Explicitly download frozen reward assets once, before offline training."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
import torch
from torchvision.models import ConvNeXt_Base_Weights
weights=ConvNeXt_Base_Weights.IMAGENET1K_V1
state=weights.get_state_dict(progress=True,check_hash=True)
torch.save(state,root/'convnext_base_imagenet1k_v1.pt');del state
from transformers import AutoModel
model=AutoModel.from_pretrained('facebook/dinov2-small');model.save_pretrained(root/'dinov2-small')
print('Reward assets saved at',root)
