# FlowMap-OPD on ImageNet 256

Code for the class-conditional ImageNet 256 experiments of FlowMap-OPD: three MeanFlow SiT-XL/2 teachers are
post-trained with FlowMap-GRPO, one per reward (MMD diversity reward of Miao et al., classifier log-probability,
DINO cosine similarity), and each is distilled into a MeanFlow SiT-B/2 student (LoRA) on the states of the
student's own few-step rollouts. For every reward, twelve supervision configurations are trained from the same
pretrained B/2 model.

## Layout

| Path | Content |
|---|---|
| `train_flowmap_opd.py` | FlowMap-OPD student trainer |
| `opd_losses.py` | the supervision losses and the per-state measurements logged during evaluation |
| `opd_common.py` | model loading, LoRA, rollouts, interval sampling, evaluation |
| `teacher_grpo/train_xl_distributed.py` | multi-GPU FlowMap-GRPO training of the XL/2 teachers |
| `teacher_grpo/reward_suite.py`, `teacher_grpo/diversity_reward.py` | the rewards |
| `teacher_grpo/flowmap_policy.py` | stochastic rollout kernels, log-probabilities, sampling grids |
| `teacher_grpo/evaluate.py` | FID / precision / recall and further set metrics |
| `teacher_grpo/train_diversity_grpo.py`, `teacher_grpo/common.py` | helpers shared by the trainers (EMA, checkpoints, VAE, Inception features); `xl2_base_recipe.json` holds the base FlowMap-GRPO hyperparameters |
| `teacher_grpo/prepare_refs.py`, `prepare_dino_refs.py`, `prepare_reward_models.py` | feature banks and frozen reward models |
| `teacher_grpo/launch_reward_experiments.py`, `model_zoo/xl_to_b2_sweep.py` | Python launchers that build the teacher and student command lines |
| `teacher_grpo/eval_reward_metrics.py` | evaluation of a backbone or adapter with the reward metrics |
| `model_zoo/download.py` | download of the pretrained MeanFlow checkpoints |
| `model_zoo/eval_b2_step_sweep.py` | evaluation of a checkpoint at several sampling step counts |
| `model_zoo/eval_fid50k.py` | FID with 50,000 generated images |
| `scripts/` | one launch script per experiment |
| `tests/`, `teacher_grpo/tests/` | CPU unit tests |

## Setup

Python 3.10 with a CUDA build of PyTorch:

```bash
pip install -r requirements.txt
```

The SiT MeanFlow network definition is imported from
[HaoyiZhu/MeanFlow-PyTorch](https://github.com/HaoyiZhu/MeanFlow-PyTorch) (MIT licence). Clone it next to the code
(commit `cf7cd11`), or point `MEANFLOW_REPO` to an existing clone:

```bash
git clone https://github.com/HaoyiZhu/MeanFlow-PyTorch third_party/MeanFlow-PyTorch
git -C third_party/MeanFlow-PyTorch checkout cf7cd11
```

## Data and checkpoints

All paths have repository-relative defaults and can be overridden by the environment variables of
`scripts/env.sh` (`XL_CKPT`, `B_CKPT`, `IMAGENET_DATA`, `FEATS`, `ASSETS`, `RUNS`).

| What | Default location | Source |
|---|---|---|
| Pretrained MeanFlow SiT-XL/2 and SiT-B/2 (EMA) | `checkpoints/sit_xl_2_meanflow_ema.pt`, `checkpoints/sit_b_2_meanflow_ema.pt` | released by [zhuyu-cs/MeanFlow](https://github.com/zhuyu-cs/MeanFlow); `model_zoo/download.py` fetches them |
| ImageNet-1k at 256x256, parquet shards `train-*.parquet` | `data/imagenet1k_256/data/` | Hugging Face dataset `benjamin-paine/imagenet-1k-256x256` |
| Inception feature bank (50 reference and 50 held-out real images per class) | `data/inception_feats.pt` | built by `teacher_grpo/prepare_refs.py` |
| ConvNeXt-Base (torchvision `IMAGENET1K_V1`), DINOv2-small, DINO reference bank | `data/reward_assets/` | `teacher_grpo/prepare_reward_models.py`, `teacher_grpo/prepare_dino_refs.py` |
| VAE `stabilityai/sd-vae-ft-ema` | Hugging Face cache | downloaded by `diffusers` on first use |

After placing the ImageNet shards, one script prepares everything else (one GPU):

```bash
bash scripts/prepare.sh
```

The feature banks are built from the first six training shards; `scripts/eval_fid50k.sh` reads all 40 training
shards.

## Running the experiments

### Teachers (FlowMap-GRPO, 8 GPUs each)

```bash
bash scripts/train_teacher.sh mmd
bash scripts/train_teacher.sh classifier
bash scripts/train_teacher.sh dino_prototype
```

Each run trains a rank-64 LoRA on the pretrained XL/2 model for up to 1000 epochs, saves a checkpoint and evaluates
the raw and EMA weights every 25 epochs, and writes to `runs/teachers/XL2_<reward>/`. The teacher trainer logs to
Weights & Biases; set `WANDB_API_KEY` or `WANDB_API_KEY_FILE` (and optionally `WANDB_ENTITY`). The students in the
paper use the raw weights of epoch 175 (MMD), epoch 600 (classifier) and epoch 500 (DINO); these are the defaults
of `scripts/train_student.sh`.

### Students (FlowMap-OPD, one GPU each)

```bash
bash scripts/train_student.sh <reward> <configuration>     # one run
bash scripts/train_students_all.sh <reward>                # the twelve configurations of one reward
```

`<reward>` is `mmd`, `classifier` or `dino_prototype`. The twelve configurations:

| Configuration | Paper term | Trainer arguments |
|---|---|---|
| `velocity_consistency_<c>`, c in {0, 0.01, 0.1, 1, 10} | decoupled velocity supervision with consistency penalty weight λ_c = c (the paper's method: c = 0.01) | `--route vc --lambda-c <c>` |
| `stochastic_map_<l>`, l in {0.1, 0.2, 0.4, 0.8} | stochastic flow-map supervision with λ = l, ε = 0.01 | `--route map_noisy --lam <l> --anchor-eps 0.01` |
| `deterministic_map` | deterministic flow-map supervision (map regression) | `--route map_det` |
| `source_induced` | source-induced velocity supervision | `--route source --diag-frac 0.75 --weight-mode unit --adaptive-p 1 --adaptive-eps 1e-6 --grad-rule stop_correction` |
| `destination_induced` | destination-induced velocity supervision | `--route dest --diag-frac 0 --weight-mode unit --adaptive-p 1 --adaptive-eps 1e-6 --grad-rule stop_correction` |

All configurations share the remaining arguments (see `scripts/train_student.sh`): 300 epochs, 256 student
rollouts and four updates per epoch, AdamW with learning rate 1e-4, rank-64 LoRA with scaling 128, evaluation
and a checkpoint every 25 epochs. Set `WANDB=1` to log to Weights & Biases.

### Evaluation

The student trainer evaluates during training and at epoch 300 (5,000 generated images over classes 0-99 against
2,000 held-out real images for the reported metrics, and the other 3,000 real images as validation split), so the
numbers of the main table are in `eval.jsonl` of each run. Additional scripts:

```bash
bash scripts/eval_base.sh                  # pretrained B/2 model with the classifier and DINO reward metrics
bash scripts/eval_step_counts.sh mmd       # epoch-300 students at 4, 5, 8 and 16 sampling steps
bash scripts/eval_fid50k.sh                # FID with 50,000 samples (base, MMD teacher, MMD students)
```

The teachers are evaluated by their own trainer (`eval_epochXXXX.json` in the teacher run directory).

## Names in the code and in the paper

| Paper | Code |
|---|---|
| FlowMap-OPD student training | `train_flowmap_opd.py` |
| FlowMap-GRPO teacher training | `teacher_grpo/train_xl_distributed.py` |
| MeanFlow parameterization | `--family mf` |
| consistency-model parameterization | `--family cm` |
| flow-map supervision | `--route map_det` (deterministic), `--route map_noisy` (stochastic; `--lam`, `--anchor-eps`) |
| induced velocity supervision | `--route source` (source induced), `--route dest` (destination induced) |
| decoupled velocity supervision | `--route vc` (`opd_losses.vc_loss`) |
| consistency penalty weight λ_c | `--lambda-c` |
| velocity weight w_v = 1 | `w_v` of `opd_losses.vc_loss` |
| stop-gradient on the Jacobian-vector product | the detached derivative in `opd_losses.vc_loss` |
| destination time: next grid time with probability 0.5, else uniform in (0, t) | `--p-native 0.5` |
| fraction of diagonal queries (induced-source recipe: 0.75) | `--diag-frac` |
| adaptive weighting of the induced losses | `--adaptive-p 1 --adaptive-eps 1e-6` |
| states from the student's own rollout | `--behavior student` |
| K = 3 sampling on the grid [1, 0.75, 0.5, 0.25, 0] | `--eval-steps 4`; metrics named `4step` |
| K = 4 sampling on linspace(1, 0.05, 5) followed by 0 | `--eval-legacy5`; metrics named `5step_legacy` |
| K = 3, 4, 7, 15 on linspace(1, 0.05, K + 1) followed by 0 | `model_zoo/eval_b2_step_sweep.py` with 4, 5, 8, 16 steps |
| MMD / classifier / DINO reward | `--reward mmd` / `classifier` / `dino_prototype` |
| classifier log-probability log p_y | metric `reward_cls_logprob` |
| DINO cosine similarity | metric `reward_prototype_score` |
| FID-50k | `model_zoo/eval_fid50k.py` |

## Outputs

A student run directory `runs/students/<reward>/B2_from_XL2_<reward>_<configuration>/` contains

- `args.json`: all arguments of the run;
- `metrics.jsonl`: training losses, gradient norms and the per-state measurements;
- `eval.jsonl`: one line per evaluation with FID, precision, recall (and the reward metrics) for each sampler;
- `checkpoints/epochXXXX.pt`, `checkpoints/final.pt`: LoRA weights; `checkpoints/latest_state.pt`: full state used by `--resume auto`;
- `samples/`: image grids of each evaluation;
- `selected.json`: the epoch with the lowest validation FID.

A teacher run directory `runs/teachers/XL2_<reward>/` contains `args.json`, `metrics.jsonl`,
`eval_epochXXXX.json`, `checkpoints/` and `samples/`. The step-count and FID-50k scripts write a `result.json`
per evaluated model under `runs/b2_step_sweep/` and `runs/fid50k/`.

## Tests

The unit tests run on CPU:

```bash
bash tests/run_tests.sh
python tests/test_reward_suite.py
python tests/test_rollout_ode.py
(cd teacher_grpo && python -m pytest tests/test_core.py -q)
```

## Upstream projects

- `teacher_grpo/flowmap_policy.py` and the training loop of `teacher_grpo/train_diversity_grpo.py` and
  `teacher_grpo/train_xl_distributed.py` are ports of
  [FlowMap-GRPO](https://github.com/ZhiqiLi-CG/FlowMap-GRPO) to the SiT MeanFlow model.
- `teacher_grpo/diversity_reward.py` implements the diversity reward of Miao et al., "Training Diffusion Models
  Towards Diverse Image Generation with Reinforcement Learning" (CVPR 2024); the evaluation setting follows the
  same paper.
- The network definition (`models/sit_meanflow.py`) is used from
  [HaoyiZhu/MeanFlow-PyTorch](https://github.com/HaoyiZhu/MeanFlow-PyTorch) without modification and is not
  copied into this directory.
- The pretrained checkpoints are those of [zhuyu-cs/MeanFlow](https://github.com/zhuyu-cs/MeanFlow).
