"""B/2 checkpoints sampled with 4/5/8/16 steps on the grids linspace(1, 0.05, n) + 0."""
import argparse,json,os,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
BASE=os.environ.get('B_CKPT','checkpoints/sit_b_2_meanflow_ema.pt')
ROOT=Path(os.environ.get('STEP_SWEEP_OUT','runs/b2_step_sweep'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',required=True,help='output name, e.g. base or velocity_consistency_0.01')
    p.add_argument('--checkpoint',default=None,help='student checkpoint (final.pt); omit for the pretrained B/2 model')
    p.add_argument('--wandb',action='store_true');p.add_argument('--wandb-entity',default=None);a=p.parse_args()
    job=dict(key=a.key,checkpoint=a.checkpoint)
    import torch
    from opd_common import DEFAULT_FEATS,InceptionFeatures,evaluate_model,eval_samplers,load_base,load_student_checkpoint,load_vae
    torch.set_grad_enabled(False);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/job['key'];out.mkdir(parents=True,exist_ok=True)
    config=dict(**job,backbone=BASE,steps=[4,5,8,16],terminal_sigma=.05,classes='0-99',generated_per_class=50,
                test_real_per_class=20,val_real_per_class=30,seed=1234,weights='raw',precision='fp32')
    run=None
    if a.wandb:
        import wandb
        run=wandb.init(project='flowmap_opd',entity=a.wandb_entity,name='B2_steps_'+job['key'],dir=str(out),config=config)
    model=load_student_checkpoint(job['checkpoint'],BASE) if job['checkpoint'] else load_base(BASE).eval().requires_grad_(False)
    vae,inception=load_vae(),InceptionFeatures();bank=torch.load(DEFAULT_FEATS,map_location='cuda',weights_only=False)
    result=dict(config=config,status='running',eval={});start=time.monotonic()
    for n in config['steps']:
        schedule=eval_samplers([n],device='cpu',terminal_sigma=.05)[0][1]
        print('EVAL_START',job['key'],n,schedule['t'].tolist()+[0.],flush=True)
        metrics=evaluate_model(model,vae,inception,bank,list(range(100)),50,[n],seed=1234,terminal_sigma=.05,grid_path=str(out/'{name}.png'))
        result['eval'].update(metrics);result['elapsed_seconds']=time.monotonic()-start
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        if run:run.log({f'{s}/{split}/{k}':v for s,m in metrics.items() for split,vals in m.items() for k,v in vals.items()})
        print('EVAL_DONE',job['key'],n,json.dumps(metrics),flush=True)
    result['status']='completed';(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    if run:run.finish()
