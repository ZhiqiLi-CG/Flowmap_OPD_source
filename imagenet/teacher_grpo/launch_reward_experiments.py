"""Portable CLI: prepare a reward-specific teacher or one of the B/2 OPD recipes."""
import argparse,json,os,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model_zoo.xl_to_b2_sweep import RECIPES
REWARDS=['mmd','classifier','classifier_margin','dino_prototype','dino_mahalanobis','recall','classifier_diversity']

def build(a):
    name='XL2_'+a.reward+'_s'+str(a.seed)
    shared=['--feats',a.feats,'--wandb-project',a.wandb_project]
    if a.wandb_entity:shared+=['--wandb-entity',a.wandb_entity]
    if a.stage=='teacher':
        cmd=[sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={a.gpus}',str(ROOT/'teacher_grpo/train_xl_distributed.py'),
             '--run-name',name,'--reward',a.reward,'--ckpt',a.xl_ckpt,'--run-root',a.run_root,'--max-epochs',str(a.epochs or 1000),
             '--classifier-weights',str(Path(a.reward_assets)/'convnext_base_imagenet1k_v1.pt'),
             '--dino-model',str(Path(a.reward_assets)/'dinov2-small'),'--dino-bank',str(Path(a.reward_assets)/'dino_refs.pt'),
             '--diversity-beta',str(a.diversity_beta),'--recall-k',str(a.recall_k),'--cov-shrinkage',str(a.cov_shrinkage),'--seed',str(a.seed)]+shared
    else:
        if not a.teacher_checkpoint:raise ValueError('Student stage requires a frozen --teacher-checkpoint')
        recipe=dict(RECIPES)[a.recipe]
        tag=getattr(a,'teacher_tag','') or ''
        cmd=[sys.executable,str(ROOT/'train_flowmap_opd.py'),'--run-name',f'B2_from_XL2_{a.reward}_{tag+"_" if tag else ""}{a.recipe}_s{a.seed}',
             '--ckpt',a.b_ckpt,'--teacher-ckpt',a.xl_ckpt,'--teacher-lora',a.teacher_checkpoint,'--family','mf',
             '--rollout-family','mf','--behavior','student','--lam-roll','0','--p-native','0.5','--source-direction','student',
             '--source-target','direct','--dest-query','student','--deriv','jvp','--seed',str(a.seed),'--lr','1e-4',
             '--rollouts-per-epoch','256','--updates-per-epoch','4','--sample-batch-size','16','--train-batch-size','16',
             '--max-epochs',str(a.epochs or 300),'--eval-freq','25','--eval-steps','4','--eval-legacy5','--select-steps','4',
             '--save-freq','25','--wandb','--resume','auto','--run-root',a.run_root]+recipe+shared
        if a.teacher_weights=='ema':cmd+=['--teacher-ema']
        if a.reward_eval_config:cmd+=['--reward-eval-config',a.reward_eval_config]
    if getattr(a,'smoke',False):
        idx=cmd.index('--run-name')+1;cmd[idx]+='_smoke'
        if a.stage=='teacher':cmd+=['--smoke','--max-epochs','1','--groups-per-epoch',str(2*a.gpus),'--group-size','6','--sample-batch-size','2','--train-batch-size','2','--save-freq','1']
        else:cmd+=['--max-epochs','1','--classes','0-7','--eval-per-class','4','--probe-size','8','--rollouts-per-epoch','8','--updates-per-epoch','1','--sample-batch-size','2','--train-batch-size','2','--skip-initial-eval']
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['teacher','student'],required=True);p.add_argument('--reward',choices=REWARDS,required=True)
    p.add_argument('--xl-ckpt',required=True);p.add_argument('--b-ckpt');p.add_argument('--feats',required=True)
    p.add_argument('--run-root',required=True);p.add_argument('--reward-assets',required=True)
    p.add_argument('--gpus',type=int,choices=[1,2,4,8],default=8);p.add_argument('--epochs',type=int);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--teacher-checkpoint');p.add_argument('--teacher-weights',choices=['raw','ema'],default='raw')
    p.add_argument('--recipe',choices=[n for n,_ in RECIPES],default='velocity_consistency_0.01')
    p.add_argument('--reward-eval-config',help='Teacher args.json with paths remapped to this machine')
    p.add_argument('--teacher-tag',default='',help='Inserted into student run names, e.g. e0600_raw, so sweeps against different teacher checkpoints stay distinct')
    p.add_argument('--diversity-beta',type=float,default=1);p.add_argument('--recall-k',type=int,default=3);p.add_argument('--cov-shrinkage',type=float,default=.1)
    p.add_argument('--smoke',action='store_true');p.add_argument('--wandb-project',default='flowmap_opd');p.add_argument('--wandb-entity');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.stage=='student' and not a.b_ckpt:p.error('--b-ckpt required for student')
    if a.stage=='student' and a.reward!='mmd' and not a.reward_eval_config and not a.dry_run:
        p.error('--reward-eval-config is required for new-reward students so their teacher reward is monitored')
    cmd=build(a);print(shlex.join(cmd),flush=True)
    if a.dry_run:return
    for path in [a.xl_ckpt,a.feats]+([a.b_ckpt,a.teacher_checkpoint] if a.stage=='student' else []):
        if not Path(path).is_file():raise FileNotFoundError(path)
    env=os.environ.copy();env['DIVERSITY_GRPO_DIR']=str(ROOT/'teacher_grpo');env['WANDB_MODE']='online'
    subprocess.run(cmd,check=True,cwd=ROOT,env=env)
if __name__=='__main__':main()
