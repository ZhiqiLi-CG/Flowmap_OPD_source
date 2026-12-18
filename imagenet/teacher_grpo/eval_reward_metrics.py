"""Evaluate one backbone (optionally with a LoRA adapter) under the teacher protocol, with one or more frozen reward
suites observing the same generated images: classes 0-99, 50 images/class, 1-step, uniform 4-step and legacy 5-step,
seed 1234, FID / P / R against the held-out real bank. Each reward suite is defined by a teacher run's args.json,
exactly as students monitor it (--reward-eval-config), so numbers are comparable with the teacher evaluations."""
import argparse,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from opd_common import InceptionFeatures,evaluate_model,load_base,load_teacher,load_vae
from teacher_grpo.reward_suite import RewardSuite
from teacher_grpo.train_diversity_grpo import setup_wandb

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--ckpt',required=True);p.add_argument('--lora',default=None,help='teacher/student adapter checkpoint to merge (default: bare backbone)')
p.add_argument('--lora-ema',action='store_true');p.add_argument('--feats',required=True)
p.add_argument('--reward-eval-config',action='append',required=True,help='teacher args.json defining one frozen reward suite; repeatable')
p.add_argument('--run-name',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=1234)
p.add_argument('--wandb',action='store_true');p.add_argument('--wandb-project',default='flowmap_opd');p.add_argument('--wandb-entity',default=None)
a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
torch.set_grad_enabled(False);torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
model=load_teacher(a.lora,a.ckpt,use_ema=a.lora_ema) if a.lora else load_base(a.ckpt).requires_grad_(False)
vae=load_vae();inception=InceptionFeatures()
bank=torch.load(a.feats,map_location='cuda',weights_only=False);classes=list(range(100))
result=dict(config=dict(ckpt=a.ckpt,lora=a.lora,lora_ema=a.lora_ema,model=model.opd_model_name,latent_scale=model.opd_latent_scale,seed=a.seed,
                        classes='0-99',generated_per_class=50,reward_eval_configs=a.reward_eval_config),status='running',eval={})
a.resume=None;wandb=setup_wandb(a,str(out)) if a.wandb else None
if wandb:wandb.config.update(result['config'],allow_val_change=True)
started=time.time()
for config_path in a.reward_eval_config:
    reward_args=argparse.Namespace(**json.loads(Path(config_path).read_text()))
    suite=RewardSuite(reward_args,inception,bank['ref'][:,:reward_args.num_ref])
    metrics={}
    for steps,legacy in [([1],False),([4],False),([],True)]:
        label='5step_legacy' if legacy else f'{steps[0]}step'
        metrics.update(evaluate_model(model,vae,inception,bank,classes,50,steps,seed=a.seed,legacy5=legacy,reward_suite=suite,
                                      grid_path=str(out/f'{reward_args.reward}_{{name}}.png')))
        print('EVAL',reward_args.reward,label,json.dumps({k:v for k,v in metrics[label]['test'].items() if k.startswith('reward_') or k in ('fid','precision','recall')}),flush=True)
    result['eval'][reward_args.reward]=metrics;result['elapsed_seconds']=time.time()-started
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    if wandb:
        wandb.log({f'{reward_args.reward}/{label}/{split}/{k}':v for label,splits in metrics.items() for split,vals in splits.items() for k,v in vals.items()})
        wandb.log({f'samples/{reward_args.reward}/{label}':wandb.Image(str(out/f'{reward_args.reward}_{label}.png')) for label in metrics})
    del suite;torch.cuda.empty_cache()
result['status']='completed';(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
if wandb:wandb.finish()
print('REWARD_EVAL_COMPLETED',model.opd_model_name,flush=True)
