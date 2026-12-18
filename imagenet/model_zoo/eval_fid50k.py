"""Large-sample FID on the trained classes: 50,000 generated images over classes 0-99 (500 per class, 4 native steps,
uint8 quantisation) against the Inception moments of ALL real training images of those classes.
  python model_zoo/eval_fid50k.py ref                      -> $FID_REF (Inception moments of the real images)
  python model_zoo/eval_fid50k.py NAME base|teacher|student [PATH]
Paths: IMAGENET_DATA (parquet shards), FID_REF, FID_OUT, B_CKPT, XL_CKPT (environment variables, defaults below)."""
import glob, io, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from pytorch_fid.fid_score import calculate_frechet_distance
from opd_common import InceptionFeatures, load_vae, decode_latents, decoder_for_model, rollout_states, load_teacher, load_student_checkpoint, load_base
REF = os.environ.get("FID_REF", "data/fid_stats/in256_c0-99_train_stats.npz")
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
inception = InceptionFeatures()
if sys.argv[1] == "ref":
    import pyarrow.parquet as pq
    from PIL import Image
    shards = sorted(glob.glob(os.path.join(os.environ.get("IMAGENET_DATA", "data/imagenet1k_256/data"), "train-*.parquet"))); assert len(shards) == 40, len(shards)
    feats, counts = [], np.zeros(100, dtype=np.int64)
    for sh in shards:
        for batch in pq.ParquetFile(sh).iter_batches(batch_size=2048, columns=["image", "label"]):
            labels = batch.column("label").to_pylist(); images = batch.column("image").to_pylist()
            keep = [np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB")) for im, lb in zip(images, labels) if lb < 100]
            for lb in labels:
                if lb < 100: counts[lb] += 1
            for i in range(0, len(keep), 256):
                x = torch.from_numpy(np.stack(keep[i:i + 256])).cuda().permute(0, 3, 1, 2).float() / 255.0
                assert x.shape[1:] == (3, 256, 256)
                feats.append(inception(x).cpu().numpy())
        print("REF", Path(sh).name, int(counts.sum()), flush=True)
    f = np.concatenate(feats); assert len(f) == counts.sum()
    os.makedirs(os.path.dirname(REF) or ".", exist_ok=True)
    np.savez(REF, mu=np.mean(f, axis=0, dtype=np.float64), sigma=np.cov(f, rowvar=False, dtype=np.float64), n=len(f), counts=counts)
    print("REF_DONE", len(f), "min/max per class", counts.min(), counts.max(), flush=True); sys.exit(0)
name, kind = sys.argv[1], sys.argv[2]; path = sys.argv[3] if len(sys.argv) > 3 else None
out = Path(os.environ.get("FID_OUT", "runs/fid50k")) / name; out.mkdir(parents=True, exist_ok=True)
ref = np.load(REF)
B_CKPT = os.environ.get("B_CKPT", "checkpoints/sit_b_2_meanflow_ema.pt")
XL_CKPT = os.environ.get("XL_CKPT", "checkpoints/sit_xl_2_meanflow_ema.pt")
model = (load_base(B_CKPT).requires_grad_(False) if kind == "base" else
         load_teacher(path, ckpt=XL_CKPT) if kind == "teacher" else load_student_checkpoint(path, ckpt=B_CKPT))
vae = load_vae(); decoder = decoder_for_model(vae, model)
N, B, seed = 50000, 50, 20260927
rng = torch.Generator("cuda").manual_seed(seed)
feats = np.empty((N, 2048), dtype=np.float32); nodes = torch.linspace(1, 0, 5).tolist(); t0 = time.time()
for s in range(0, N, B):
    y = (torch.arange(s, s + B, device="cuda") % 100)        # 500 images per class, classes 0-99
    z = torch.randn(B, 4, 32, 32, device="cuda", generator=rng)
    lat = rollout_states(model, z, y, nodes)[2]
    assert torch.isfinite(lat).all()
    imgs = decode_latents(decoder, lat).mul(255).to(torch.uint8).float().div(255)
    feats[s:s + B] = inception(imgs).cpu().numpy()
    if (s + B) % 5000 == 0: print("PROGRESS", s + B, round(time.time() - t0), flush=True)
mu = np.mean(feats, axis=0, dtype=np.float64); sigma = np.cov(feats, rowvar=False, dtype=np.float64)
fid = float(calculate_frechet_distance(mu, sigma, ref["mu"], ref["sigma"]))
(out / "result.json").write_text(json.dumps(dict(name=name, kind=kind, path=path, fid=fid, samples=N, ref_n=int(ref["n"]), steps=4, seed=seed)) + "\n")
print("FID_RESULT", name, fid, flush=True)
