"""Frozen-teacher manifest and the twelve MeanFlow student configurations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDENT = os.environ.get('B_CKPT', 'checkpoints/sit_b_2_meanflow_ema.pt')
TEACHER = os.environ.get('XL_CKPT', 'checkpoints/sit_xl_2_meanflow_ema.pt')
RECIPES = [(f'velocity_consistency_{v}', ['--route','vc','--lambda-c',str(v)]) for v in [0,0.01,0.1,1,10]]
RECIPES += [(f'stochastic_map_{v}', ['--route','map_noisy','--lam',str(v),'--anchor-eps','0.01']) for v in [0.1,0.2,0.4,0.8]]
RECIPES += [('deterministic_map',['--route','map_det'])]
for name, route, diag in [('source_induced','source','0.75'),('destination_induced','dest','0')]:
    RECIPES.append((name,['--route',route,'--diag-frac',diag,'--weight-mode','unit',
                          '--adaptive-p','1','--adaptive-eps','1e-6','--grad-rule','stop_correction']))

def command(selection, index, smoke=False):
    name, recipe = RECIPES[index]
    run_name = f"B2_from_XL2_e{selection['epoch']:04d}_{selection['weights']}_{name}_s0"
    if smoke:
        run_name += '_pipeline_smoke'
    cmd = [sys.executable,str(ROOT/'train_flowmap_opd.py'),'--run-name',run_name,
           '--ckpt',STUDENT,'--teacher-ckpt',TEACHER,'--teacher-lora',selection['checkpoint'],
           '--family','mf','--rollout-family','mf','--behavior','student','--lam-roll','0',
           '--p-native','0.5','--source-direction','student','--source-target','direct',
           '--dest-query','student','--deriv','jvp','--seed','0','--lr','1e-4',
           '--rollouts-per-epoch','256','--updates-per-epoch','4',
           '--sample-batch-size','16','--train-batch-size','16','--max-epochs','300',
           '--eval-freq','25','--eval-steps','4','--eval-legacy5','--select-steps','4',
           '--save-freq','25','--wandb','--wandb-project','flowmap_opd',
           '--resume','auto'] + recipe
    if selection['weights'] == 'ema':
        cmd += ['--teacher-ema']
    if smoke:
        cmd += ['--max-epochs','1','--rollouts-per-epoch','16','--sample-batch-size','8',
                '--train-batch-size','8','--classes','0-7','--eval-per-class','4',
                '--probe-size','4','--skip-initial-eval']
    return cmd

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--selection', required=True)
    p.add_argument('--index',type=int,required=True,choices=range(12))
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    selection=json.loads(Path(a.selection).read_text())
    ckpt=Path(selection['checkpoint'])
    if not ckpt.is_file() or ckpt.stat().st_size != selection['checkpoint_bytes']:
        raise RuntimeError('Frozen teacher checkpoint is missing or has changed size')
    if 'checkpoint_sha256' in selection:
        import hashlib
        with ckpt.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None
            if digest is None:
                f.seek(0); h=hashlib.sha256()
                for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
                digest=h.hexdigest()
        if digest != selection['checkpoint_sha256']:raise RuntimeError('Teacher hash changed')
    print('FROZEN_TEACHER',json.dumps(selection),flush=True)
    subprocess.run(command(selection,a.index,a.smoke),check=True,cwd=ROOT)
    if a.smoke: print('CROSS_CAPACITY_PIPELINE_SMOKE_PASSED',flush=True)
