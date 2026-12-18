# FlowMap-OPD

Official code for **FlowMap-OPD: On-Policy Distillation for Few-Step Flow-Map Generators**.

[Paper](https://arxiv.org/abs/2609.37851) · [Project page](https://zhiqili-cg.github.io/Flowmap_OPD_project/)

Zhiqi Li<sup>1</sup>, Cheng Wan<sup>2</sup>, Bo Zhu<sup>1</sup> &nbsp; (<sup>1</sup>Georgia Institute of Technology, <sup>2</sup>Cornell University)

FlowMap-OPD distills teachers into a few-step flow-map student (MeanFlow, consistency models) on the states the
student visits with its own sampler. State collection and supervision are separate: the student rolls out with its
native few-step sampler, and at the visited states the teacher supervises the flow map, velocities induced from it,
or the instantaneous velocity, which a separately weighted consistency penalty links to the map. The form we use is
decoupled velocity supervision with a small consistency weight: *sample with the flow map, learn the velocity*.

This repository contains the training code of the main experiments of the paper.

| Directory | Experiment | Student | Teachers |
| --- | --- | --- | --- |
| [`flux/`](flux) | three specialists → one student | FLUX.1-lite MeanFlow, 5 NFE | OCR, PickScore and GenEval specialists (FlowMap-GRPO) |
| [`sd35/`](sd35) | three specialists → one student | AnyFlow SD3.5-Medium, 5 NFE | OCR, PickScore and GenEval specialists (FlowMap-GRPO) |
| [`imagenet/`](imagenet) | comparison of supervision choices, XL/2 → B/2 | MeanFlow B/2, ImageNet 256 | MeanFlow XL/2 adapted to three rewards (FlowMap-GRPO) |

`flux/` and `sd35/` are self-contained: each holds its trainer, its config and the library code it runs with.
`dataset/` holds the prompt sets they share (`ocr`, `pickscore`, `geneval`; both directories link to it).
`imagenet/` has its own [README](imagenet/README.md).

## Supervision choices in the code

The text-to-image trainers call the supervision a *route* (`config.opd.route`).

| Paper | Route | Loss at a visited state (x, t) |
| --- | --- | --- |
| Decoupled velocity supervision + consistency penalty (ours) | `vc` | ‖v_S(x,t) − v_T(x,t)‖² + λ_c ‖u_S(x,t,r) + (t−r)·sg[d/dt u_S] − v_S(x,t)‖², the derivative taken with one forward-mode JVP |
| Velocity supervision only | `diagonal` | `vc` with λ_c = 0 |
| Flow-map supervision, deterministic | `map_det` | ½‖ψ_S − ψ_T‖² on the native interval |
| Flow-map supervision, stochastic kernel | `map_noisy` | KL between the student's and the teacher's anchored stochastic transitions |
| Induced velocity supervision | `source`, `dest` | the map's average velocity regressed onto the target induced from the teacher velocity at the source or at the destination state |

v(x,t) = u(x,t,t) is the instantaneous velocity of a flow map with average velocity u, and ψ(x,t,r) = x − (t−r)·u(x,t,r).
In `vc` the interval end r is the next node of the sampler with probability `p_native` = 0.5 and uniform on (0, t)
otherwise. With several teachers, every prompt is supervised by the teacher of its task.

## FLUX.1-lite MeanFlow (`flux/`)

**Environment.** Python 3.10; the runs of the paper use 8 GPUs.

```bash
cd flux
pip install -r requirements.txt
```

**Checkpoints.**

| What | Where to get it | Default location (under `flux/`) |
| --- | --- | --- |
| FLUX.1-lite base | [Freepik/flux.1-lite-8B](https://huggingface.co/Freepik/flux.1-lite-8B) | Hugging Face id, or `MEANFLOW_FLUX_MODEL_PATH` |
| MeanFlow student | `flux1lite_meanflow.pt` from [Alibaba-DAMO-Academy/T2I-Distill](https://huggingface.co/Alibaba-DAMO-Academy/T2I-Distill) | `checkpoints/T2I-Distill/flux1lite_meanflow.pt` |
| Three specialists | LoRA adapters trained with [FlowMap-GRPO](https://github.com/ZhiqiLi-CG/FlowMap-GRPO) on OCR, PickScore and GenEval (the `lora_ema` directory of a checkpoint) | `checkpoints/teachers/{ocr,pickscore,geneval}/lora_ema` |

**Training.**

```bash
export MEANFLOW_FLUX_MODEL_PATH=checkpoints/flux1lite
export MEANFLOW_CHECKPOINT_PATH=checkpoints/T2I-Distill/flux1lite_meanflow.pt
bash scripts/launch/train_three_specialists.sh
```

The script runs `scripts/train_meanflow_flux_opd.py` with the entry
`ocr_pickscore_geneval_meanflow_flux_opd_3teacher_8gpu` of `config/meanflow_flux_opd.py` and the settings of the
paper: route `vc`, λ_c = 0.001, learning rate 1e-4, 300 optimizer steps. Each round the student generates 1,152
images with its deterministic 5-step sampler (prompts from the three tasks in equal shares), and the first four
states of every trajectory are supervised over two optimizer steps. LoRA rank 64, EMA of the LoRA weights.

Other supervision choices use the same script:

```bash
FLOWMAP_OPD_ROUTE=diagonal bash scripts/launch/train_three_specialists.sh
FLOWMAP_OPD_ROUTE=map_det  bash scripts/launch/train_three_specialists.sh
FLOWMAP_OPD_ROUTE=map_noisy FLOWMAP_OPD_KERNEL_NOISE=0.1 bash scripts/launch/train_three_specialists.sh
FLOWMAP_OPD_ROUTE=source   bash scripts/launch/train_three_specialists.sh
FLOWMAP_OPD_ROUTE=vc FLOWMAP_OPD_LAMBDA_C=0.01 bash scripts/launch/train_three_specialists.sh
```

| Variable | Meaning |
| --- | --- |
| `MEANFLOW_OPD_TEACHERS` | `"ocr=<dir>;pickscore=<dir>;geneval=<dir>"`, the specialists' adapters |
| `FLOWMAP_OPD_ROUTE`, `FLOWMAP_OPD_LAMBDA_C` | supervision and consistency weight |
| `FLOWMAP_OPD_LR`, `MAX_TRAIN_STEPS` | learning rate, optimizer steps |
| `RESUME_FROM` | checkpoint directory to continue from |
| `FLOWMAP_GRPO_OUTPUT_ROOT` | where the run is written (default `logs/three_teacher_opd`) |

Any `--config.<field>=<value>` argument overrides a config field.

**Outputs and evaluation.** A run directory holds `checkpoints/checkpoint-<step>/` (`lora`, `lora_ema`, training
state). Every 40 optimizer steps the trainer evaluates the EMA and the raw weights on the OCR and PickScore test
prompts and appends the results to `full_eval_metrics.jsonl`. To evaluate a checkpoint afterwards, also at other
numbers of sampling steps:

```bash
CKPT=logs/three_teacher_opd/<run>/checkpoints/checkpoint-300 FLOWMAP_OPD_EVAL_STEPS=5 bash scripts/launch/eval_checkpoint.sh
```

GenEval needs the MMDetection stack and is scored outside this trainer, with the GenEval scorer of the SD3.5
environment below (`sd35/flow_grpo/geneval_scorer.py`) on images generated from `dataset/geneval/test_metadata.jsonl`.

`tests/test_opd_3teacher.py` checks adapter switching, per-task teacher routing and the JVP against finite
differences on the real model (one GPU); `tests/test_opd_port.py` checks the loss helpers on the CPU.

## AnyFlow SD3.5-Medium (`sd35/`)

**Environment.** Python 3.10; the runs of the paper use 8 GPUs. The GenEval scorer runs inside the training process and needs
MMDetection 2.x with mmcv-full 1.x, which pin PyTorch 2.1:

```bash
cd sd35
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

pip install 'setuptools<81' wheel ninja 'packaging<25'
git clone --depth 1 --branch v1.7.1 https://github.com/open-mmlab/mmcv.git third_party/mmcv
MMCV_WITH_OPS=1 FORCE_CUDA=1 MMCV_CUDA_ARGS='-std=c++17' pip install --no-build-isolation ./third_party/mmcv
git clone --depth 1 --branch v2.28.2 https://github.com/open-mmlab/mmdetection.git third_party/mmdetection
pip install --no-build-isolation ./third_party/mmdetection
```

**Checkpoints.**

| What | Where to get it | Default location (under `sd35/`) |
| --- | --- | --- |
| SD3.5-Medium | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) | Hugging Face id, or `SD35_PATH` |
| AnyFlow SD3.5 LoRAs | `anyflow_pretrain/generator_ema.pt` and `anyflow_onpolicy/generator_ema.pt`, released with [MeanFlowNFT](https://github.com/Harahan/MeanFlowNFT) | `checkpoints/MeanFlowNFT_hf/` (`ANYFLOW_SD35_LORA_DIR`) |
| Three specialists | LoRA adapters trained with [FlowMap-GRPO](https://github.com/ZhiqiLi-CG/FlowMap-GRPO) on OCR, PickScore and GenEval; the entries `anyflow_sd35_{ocr,pickscore,geneval}_warmup10` of `config/sd35.py` with `scripts/train_sd35.py` are these runs | `checkpoints/teachers/{ocr,pickscore,geneval}/lora_ema` (`SD35_OPD_TEACHER_DIR`) |
| Mask2Former (GenEval) | the Swin-S COCO checkpoint and config of MMDetection 2.x | `GENEVAL_MMDET_CONFIG`, `GENEVAL_MASK2FORMER_CHECKPOINT` |
| CLIP ViT-L/14 (GenEval) | OpenAI CLIP | `GENEVAL_CLIP_CKPT` |

**Training.**

```bash
export SD35_PATH=stabilityai/stable-diffusion-3.5-medium
export ANYFLOW_SD35_LORA_DIR=checkpoints/MeanFlowNFT_hf
bash scripts/launch/train_three_specialists.sh
```

The script runs `scripts/train_sd35_opd.py` with the entry `three_specialists` of `config/sd35_opd.py`: decoupled
velocity supervision with λ_c = 0.001, 1,152 deterministic 5-step rollouts per round, two optimizer steps per round,
learning rate 3e-4 with a 10-step warmup, LoRA rank 64, 300 optimizer steps. `--config.opd.lambda_c=<value>` changes
the consistency weight.

**Outputs and evaluation.** The trainer evaluates on the three test sets (OCR, PickScore, GenEval) every 20
optimizer steps, with the EMA weights and the raw weights, and appends the results to `full_eval_metrics.jsonl` in
the run directory (`ANYFLOW_SD35_OUTPUT_ROOT`, default `logs/anyflow_sd35`); checkpoints are in `checkpoints/`.

## Citation

```bibtex
@article{li2026flowmapopd,
  title   = {FlowMap-OPD: On-Policy Distillation for Few-Step Flow-Map Generators},
  author  = {Li, Zhiqi and Wan, Cheng and Zhu, Bo},
  journal = {arXiv preprint arXiv:2609.37851},
  year    = {2026}
}
```

## Acknowledgements

`flux/` and `sd35/` build on [FlowMap-GRPO](https://github.com/ZhiqiLi-CG/FlowMap-GRPO) and
[Flow-GRPO](https://github.com/yifan123/flow_grpo) (training framework and reward functions, MIT license). The
MeanFlow FLUX.1-lite student and its model code are from
[T2I-Distill](https://huggingface.co/Alibaba-DAMO-Academy/T2I-Distill) (`flux/third_party/T2I-Distill`). The AnyFlow
SD3.5 checkpoints and the flow-map time embedding are from [MeanFlowNFT](https://github.com/Harahan/MeanFlowNFT)
(`sd35/third_party/MeanFlowNFT`, Apache-2.0). Rewards and evaluation use
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [PickScore](https://github.com/yuvalkirstain/PickScore) and
[GenEval](https://github.com/djghosh13/geneval).
