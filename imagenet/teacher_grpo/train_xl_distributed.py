"""Synchronous multi-GPU FlowMap-GRPO training of the XL/2 teachers with random rollout nodes.
Whole class groups are sharded; reward std and gradients are global. Global batch,
PPO clipping, two optimizer updates/epoch, and EMA match the single-GPU recipe.
"""
import argparse
from collections import defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from opd_common import (load_base, load_vae, decoder_for_model, decode_latents,
                        InceptionFeatures, evaluate_model)
from teacher_grpo.train_diversity_grpo import EMA, ClassSampler, LORA_TARGETS, save_checkpoint, setup_wandb
from teacher_grpo.reward_suite import RewardSuite, add_reward_arguments, reward_asset_fingerprint
from teacher_grpo.flowmap_policy import rollout, compute_log_prob, flowmap_schedule, random_node_schedule

p = argparse.ArgumentParser()
p.add_argument('--run-name', default='XL2_GRPO_MMD_randomnodes')
p.add_argument('--max-epochs', type=int, default=1000)
p.add_argument('--groups-per-epoch', type=int, default=48)
p.add_argument('--sample-batch-size', type=int, default=24)
p.add_argument('--train-batch-size', type=int, default=8)
p.add_argument('--save-freq', type=int, default=25)
p.add_argument('--eval-freq', type=int, default=25)
p.add_argument('--smoke', action='store_true')
p.add_argument('--allow-world-size-change', action='store_true')
p.add_argument('--eval-on-resume', action='store_true')
p.add_argument('--resume', default='auto')
add_reward_arguments(p)
p.add_argument('--ckpt',default='checkpoints/sit_xl_2_meanflow_ema.pt')
p.add_argument('--feats',default='data/inception_feats.pt')
p.add_argument('--run-root',default='runs/teachers')
p.add_argument('--wandb-project',default='flowmap_opd')
p.add_argument('--wandb-entity',default=None)
p.add_argument('--group-size',type=int,default=24)
p.add_argument('--lr',type=float,default=3e-4)
p.add_argument('--seed',type=int,default=42)
a = p.parse_args()
if a.reward!='mmd' and a.run_name=='XL2_GRPO_MMD_randomnodes':
    a.run_name='XL2_GRPO_'+a.reward

# Base recipe; the command-line arguments below override it.
old = ROOT / 'teacher_grpo/xl2_base_recipe.json'
config = json.loads(old.read_text())
config.setdefault("node_min", 0.0)  # optional lower bound of the random nodes
config.update(vars(a))
config.update(model='SiT-XL/2', wandb=True,
              skip_initial_eval=True, latent_scale=.18125, eval_steps=[1,4,5],
              eval_grids=['1step','4step_uniform','5step_legacy'],
              distributed_world_size=int(os.environ['WORLD_SIZE']))
a = argparse.Namespace(**config)
rank = int(os.environ['RANK'])
local_rank = int(os.environ['LOCAL_RANK'])
world = int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(local_rank)
dist.init_process_group('nccl', timeout=timedelta(minutes=60))
assert world in (1, 2, 4, 8), 'Supported world sizes: 1, 2, 4 or 8'
assert a.beta == 0 and a.global_std and a.random_nodes and a.kernel == 'post_flow_sde'
assert a.groups_per_epoch % world == 0
assert (a.groups_per_epoch // world * a.group_size) % a.updates_per_epoch == 0
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(a.seed)  # identical adapter initialization across ranks
model = load_base(a.ckpt, device='cuda', fused_attn=True).requires_grad_(False)
lora_config = dict(r=a.lora_rank, lora_alpha=a.lora_alpha, init_lora_weights='gaussian', target_modules=LORA_TARGETS)
model = get_peft_model(model, LoraConfig(**lora_config)).eval()
params = [v for v in model.parameters() if v.requires_grad]
for v in params:
    dist.broadcast(v.data, 0)
optimizer = torch.optim.AdamW(params, lr=a.lr, betas=(.9,.999), weight_decay=1e-4, eps=1e-8)
ema = EMA(params, a.ema_decay, a.ema_interval)
vae = load_vae()
decoder = decoder_for_model(vae, model)
inception = InceptionFeatures()
bank = torch.load(a.feats, map_location='cuda', weights_only=False)
classes = list(range(100))
assert int(bank['ref_count'][classes].min()) >= a.num_ref
refs = bank['ref'][:, :a.num_ref]
reward_suite = RewardSuite(a,inception,refs)
a.reward_asset_fingerprint=reward_asset_fingerprint(a)
gen = torch.Generator('cuda').manual_seed(a.seed + 100003 * rank)
cpu_gen = torch.Generator().manual_seed(a.seed)  # shared global class queue
sampler = ClassSampler(classes, cpu_gen)
run_dir = Path(a.run_root) / a.run_name
if rank == 0:
    (run_dir/'checkpoints').mkdir(parents=True, exist_ok=True)
    (run_dir/'samples').mkdir(exist_ok=True)
dist.barrier()
start_epoch = global_step = 0
resume = run_dir/'checkpoints/latest_state.pt' if a.resume == 'auto' else Path(a.resume)
if resume.is_file():
    state = torch.load(resume, map_location='cpu', weights_only=False)
    for key in ['ckpt','groups_per_epoch','group_size','updates_per_epoch',
                'random_nodes','noise_level','reward','lr','clip_range','latent_scale',
                'classifier_weights','dino_model','dino_bank','recall_k','cov_shrinkage','diversity_beta','reward_asset_fingerprint']:
        assert state['args'].get(key, vars(a)[key] if state['args'].get('reward')=='mmd' else None) == vars(a)[key], f'Resume mismatch: {key}'
    set_peft_model_state_dict(model, state['lora'])
    optimizer.load_state_dict(state['optimizer'])
    ema.params = [v.cuda() for v in state['ema']]
    start_epoch, global_step = state['epoch'], state['global_step']
    saved_world = state['args']['distributed_world_size']
    if saved_world != world:
        assert a.allow_world_size_change, 'World-size change requires explicit opt-in'
        # Retain the global class queue. Fresh disjoint rollout RNG streams are needed
        # for the new sharding; this is not bitwise continuation of the old run.
        rng = state['rng']['ranks'][0]
        gen.manual_seed(a.seed + 100003 * rank + 1000003 * start_epoch)
        cpu_gen.set_state(rng['cpu_gen']); sampler.queue = rng['queue']
        if rank == 0:
            print(f'RESUME_WORLD_CHANGE {saved_world}->{world} epoch={start_epoch}: weights/optimizer/EMA/class_queue preserved; rollout RNG reseeded', flush=True)
    else:
        rng = state['rng']['ranks'][rank]
        gen.set_state(rng['gen']); cpu_gen.set_state(rng['cpu_gen']); sampler.queue = rng['queue']
    del state
wandb = setup_wandb(a, str(run_dir)) if rank == 0 else None
if rank == 0:
    wandb.config.update(vars(a), allow_val_change=True)
    (run_dir/'args.json').write_text(json.dumps(vars(a), indent=2)+'\n')
    log_file = (run_dir/'metrics.jsonl').open('a')
    print(f'START rank_count={world} global_groups={a.groups_per_epoch} group_size={a.group_size} epoch={start_epoch}', flush=True)

def log(record):
    if rank == 0:
        record = dict(global_step=global_step, **record)
        log_file.write(json.dumps(record)+'\n'); log_file.flush()
        wandb.log(record)

log(dict(resumed_epoch=start_epoch, world_size=world))

def checkpoint(epoch, name):
    local = dict(gen=gen.get_state(), cpu_gen=cpu_gen.get_state(), queue=sampler.queue)
    gathered = [None]*world
    dist.all_gather_object(gathered, local)
    if rank == 0:
        save_checkpoint(str(run_dir), name, model, ema, optimizer, lora_config, epoch,
                        global_step, a, dict(ranks=gathered))
    dist.barrier()

def evaluate(epoch):
    # Six independent evaluations: raw/EMA x 1-step/4-step/legacy-5-step.
    # Each task keeps the original complete 100-class metric computation.
    dist.barrier()
    tasks = [(tag, steps, legacy) for tag in ['raw', 'ema']
             for steps, legacy in [([1], False), ([4], False), ([], True)]]
    local_results = []
    for index, (tag, steps, legacy) in enumerate(tasks):
        if index % world != rank:
            continue
        if tag == 'ema': ema.swap(params)
        try:
            with torch.no_grad():
                metrics = evaluate_model(model, vae, inception, bank, classes, 50, steps,
                    legacy5=legacy, seed=a.eval_seed, reward_suite=reward_suite if a.reward not in ('mmd','mmd_rbf','gpmi','recall') else None,
                    grid_path=str(run_dir/'samples'/f'epoch{epoch:04d}_{tag}_{{name}}.png'))
        finally:
            if tag == 'ema': ema.swap(params)
        local_results.append((tag, metrics))
        print('EVAL_RANK', rank, epoch, tag,
              json.dumps({s:m['test']['fid'] for s,m in metrics.items()}), flush=True)
    gathered = [None] * world
    dist.all_gather_object(gathered, local_results)
    if rank == 0:
        merged = {'raw': {}, 'ema': {}}
        for batch in gathered:
            for tag, metrics in batch:
                merged[tag].update(metrics)
        (run_dir/f'eval_epoch{epoch:04d}.json').write_text(json.dumps(merged, indent=2)+'\n')
        for tag, metrics in merged.items():
            record = {'epoch': epoch}
            for schedule, splits in metrics.items():
                for split, vals in splits.items():
                    record.update({f'eval_{tag}/{schedule}/{split}/{k}': v for k,v in vals.items()})
            log(record)
            wandb.log({'global_step': global_step, **{
                f'samples/{tag}/{schedule}': wandb.Image(str(run_dir/'samples'/f'epoch{epoch:04d}_{tag}_{schedule}.png'))
                for schedule in metrics}})
    dist.barrier()

if start_epoch==0 and a.reward!='mmd' and not a.smoke:
    evaluate(0)

if a.eval_on_resume and start_epoch > 0 and not a.smoke:
    evaluate(start_epoch)

sched = flowmap_schedule(a.num_steps, a.terminal_sigma, a.time_shift, 'cuda', kernel=a.kernel, noise_level=a.noise_level)
num_train = min(int(a.num_steps*a.timestep_fraction), int(sched['valid'].sum()))
for epoch in range(start_epoch, a.max_epochs):
    tic = time.time()
    global_classes = sampler.next(a.groups_per_epoch)
    n_group = a.groups_per_epoch // world
    local_classes = global_classes[rank*n_group:(rank+1)*n_group]
    labels = torch.tensor(local_classes, device='cuda').repeat_interleave(a.group_size)
    with torch.no_grad():
        z = torch.randn(len(labels), 4, 32, 32, device='cuda', generator=gen)
        chunks = []
        features = []
        for zb,yb in zip(z.split(a.sample_batch_size),labels.split(a.sample_batch_size)):
            schedule = random_node_schedule(len(zb), a.num_steps, gen, 'cuda', min_gap=a.min_node_gap,
                                            kernel=a.kernel, node_min=a.node_min)
            c = rollout(model,zb,yb,schedule,a.noise_level,generator=gen)
            features.append(reward_suite.encode(decode_latents(decoder,c['final']),yb))
            chunks.append(c)
        samples = {k:torch.cat([c[k] for c in chunks]) for k in ['latents','next_latents','log_probs','t','r','h']}
        samples['labels'] = labels
        encoded = {key:torch.cat([item[key] for item in features]) for key in features[0]}
        del chunks, features
        rewards, reward_metrics = reward_suite.score(encoded,labels,gen)
        metric_keys=sorted(reward_metrics)
        metric_values=torch.tensor([reward_metrics[k] for k in metric_keys],device='cuda')
        dist.all_reduce(metric_values);metric_values/=world
        reward_metrics=dict(zip(metric_keys,metric_values.tolist()))
        reward_parts = [torch.empty_like(rewards) for _ in range(world)]
        dist.all_gather(reward_parts,rewards)
        global_rewards = torch.cat(reward_parts)
        grouped = rewards.view(-1,a.group_size)
        advantages = ((grouped-grouped.mean(1,keepdim=True))/(global_rewards.std()+1e-4)).flatten()
        samples['advantages'] = advantages.clamp(-a.adv_clip_max,a.adv_clip_max)
        assert torch.isfinite(samples['log_probs']).all() and torch.isfinite(advantages).all()
        mean_reward = torch.tensor(reward_metrics['reward_objective'],device='cuda')
    sample_seconds = time.time()-tic
    for _ in range(a.num_inner_epochs):
        perm = torch.randperm(len(labels), device='cuda', generator=gen)
        for update_idx in perm.chunk(a.updates_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            info = defaultdict(list)
            for mb in update_idx.split(a.train_batch_size):
                sample = {k:v[mb] for k,v in samples.items()}
                for j in range(num_train):
                    _,lp,_,_ = compute_log_prob(model,sample,j,sched,a.noise_level)
                    ratio = (lp-sample['log_probs'][:,j]).exp()
                    adv = sample['advantages']
                    loss = torch.maximum(-adv*ratio,-adv*ratio.clamp(1-a.clip_range,1+a.clip_range))
                    (loss.sum()/(len(update_idx)*num_train)).backward()
                    info['policy_loss'].append(loss.detach().mean())
                    info['clipfrac'].append(((ratio-1).abs()>a.clip_range).float().mean().detach())
                    info['approx_kl'].append(.5*(lp-sample['log_probs'][:,j]).square().mean().detach())
            # One averaged global gradient per optimizer update; whole groups stay intact.
            flat = torch.cat([v.grad.reshape(-1) for v in params])
            dist.all_reduce(flat);flat /= world
            if not torch.isfinite(flat).all(): raise RuntimeError('Nonfinite global gradient')
            offset=0
            for v in params:
                v.grad.copy_(flat[offset:offset+v.numel()].view_as(v));offset+=v.numel()
            del flat
            norm = torch.nn.utils.clip_grad_norm_(params,a.max_grad_norm)
            optimizer.step();ema.step(params,global_step);global_step+=1
            values = torch.stack([torch.stack(info[k]).mean() for k in sorted(info)])
            dist.all_reduce(values);values /= world
            log(dict(epoch=epoch,grad_norm=float(norm),**{k:float(v) for k,v in zip(sorted(info),values)}))
    # All replicas must still hold identical trained adapters.
    sums = torch.stack([sum(v.detach().double().sum() for v in params),sum(v.detach().double().square().sum() for v in params)])
    sums_all = [torch.empty_like(sums) for _ in range(world)];dist.all_gather(sums_all,sums)
    assert all(torch.allclose(sums,s,rtol=1e-10,atol=1e-10) for s in sums_all)
    elapsed=time.time()-tic
    log(dict(epoch=epoch+1,reward_set=float(mean_reward),sample_seconds=sample_seconds,epoch_seconds=elapsed,
             node_gap_min=float(samples['h'].min()),replica_sync_checked=1,**{'reward/'+k:v for k,v in reward_metrics.items()}))
    if rank==0: print(f'EPOCH {epoch+1} reward={float(mean_reward):.6f} grad={float(norm):.6f} seconds={elapsed:.1f} SYNC_OK',flush=True)
    if (epoch+1)%a.save_freq==0 or epoch+1==a.max_epochs:
        checkpoint(epoch+1,'final' if epoch+1==a.max_epochs else f'epoch{epoch+1:04d}')
    if not a.smoke and ((epoch+1)%a.eval_freq==0 or epoch+1==a.max_epochs): evaluate(epoch+1)
if rank==0:
    log_file.close();wandb.finish()
dist.destroy_process_group()
