"""
Build the reference / held-out real Inception feature bank from ImageNet-1k 256x256 parquet shards.

Following Miao et al. (CVPR 2024): per class, N_ref training images form the reference set X_r used by the
Diversity Reward, and a non-overlapping set of real images is kept for evaluation (Precision / Recall / FID).
"""
import argparse
import glob
import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from common import DEFAULT_FEATS, InceptionFeatures


def main(args):
    device = "cuda"
    inception = InceptionFeatures(device)
    shards = sorted(glob.glob(os.path.join(args.data_dir, "train-*.parquet")))[: args.max_shards]
    assert shards, f"no parquet shards under {args.data_dir}"
    per_class = args.num_ref + args.num_eval

    counts = np.zeros(args.num_classes, dtype=np.int64)
    feats = torch.zeros(args.num_classes, per_class, 2048)
    vis = np.zeros((args.vis_classes, args.vis_per_class, 256, 256, 3), dtype=np.uint8)

    for shard in shards:
        pf = pq.ParquetFile(shard)
        print(f"{shard}: {pf.metadata.num_rows} rows, columns={pf.schema_arrow.names}", flush=True)
        for batch in pf.iter_batches(batch_size=1024, columns=["image", "label"]):
            labels = batch.column("label").to_pylist()
            images = batch.column("image").to_pylist()
            keep_imgs, keep_pos = [], []
            for img, label in zip(images, labels):
                if counts[label] >= per_class:
                    continue
                arr = np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))
                assert arr.shape == (256, 256, 3), arr.shape
                slot = counts[label]
                if label < args.vis_classes and slot < args.vis_per_class:
                    vis[label, slot] = arr
                keep_imgs.append(arr)
                keep_pos.append((label, slot))
                counts[label] += 1
            if keep_imgs:
                x = torch.from_numpy(np.stack(keep_imgs)).to(device).permute(0, 3, 1, 2).float() / 255.0
                f = inception(x).cpu()
                for (label, slot), fi in zip(keep_pos, f):
                    feats[label, slot] = fi
        print(f"  filled: min={counts.min()} mean={counts.mean():.1f} full={(counts >= per_class).sum()}", flush=True)
        if counts.min() >= per_class:
            break

    ref_count = np.minimum(counts, args.num_ref)
    eval_count = np.clip(counts - args.num_ref, 0, args.num_eval)
    print(f"ref_count min={ref_count.min()}  eval_count min={eval_count.min()} mean={eval_count.mean():.1f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(
        {
            "ref": feats[:, : args.num_ref].clone(),
            "eval": feats[:, args.num_ref :].clone(),
            "ref_count": torch.from_numpy(ref_count),
            "eval_count": torch.from_numpy(eval_count),
            "source": "benjamin-paine/imagenet-1k-256x256 train shards: " + ",".join(os.path.basename(s) for s in shards),
            "feature": "pytorch-fid InceptionV3 pool3 (2048-d)",
        },
        args.out,
    )
    np.savez_compressed(args.out.replace(".pt", "_vis.npz"), images=vis)
    print(f"saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/imagenet1k_256/data")
    parser.add_argument("--out", default=DEFAULT_FEATS)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--num-ref", type=int, default=50)
    parser.add_argument("--num-eval", type=int, default=50)
    parser.add_argument("--max-shards", type=int, default=6)
    parser.add_argument("--vis-classes", type=int, default=100)
    parser.add_argument("--vis-per-class", type=int, default=16)
    main(parser.parse_args())
