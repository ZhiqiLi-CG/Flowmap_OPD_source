"""Training prompts drawn from several tasks: OCR prompts (with a quoted target text), PickScore prompts and GenEval
prompts (with the scorer's metadata)."""
import json
import os

import numpy as np
from torch.utils.data import Dataset

OCR_TASK = "ocr"
PICKSCORE_TASK = "pickscore"
GENEVAL_TASK = "geneval"


def read_prompts(dataset_root, split):
    with open(os.path.join(dataset_root, f"{split}.txt"), "r") as f:
        return [line.strip() for line in f if line.strip()]


def prompt_task(metadata):
    """Task of a prompt; plain TextPromptDataset items carry no task and are OCR prompts."""
    return (metadata or {}).get("task", OCR_TASK)


class MixedTaskPromptDataset(Dataset):
    """OCR prompts plus PickScore prompts, resampled so that OCR prompts make up `ocr_fraction` of the dataset.

    Every item carries metadata["task"]; the OCR reward is only defined for the OCR task, so a rollout group of a
    PickScore prompt is ranked by PickScore alone. Indices are unique across both parts, which keeps the rollout
    group ids unique. The PickScore subset is a seeded draw and therefore the same on every (re)start.
    """

    def __init__(self, ocr_dataset, pickscore_dataset, ocr_fraction=0.5, seed=0, split="train"):
        if not 0.0 < ocr_fraction < 1.0:
            raise ValueError(f"ocr_fraction must be strictly between 0 and 1; got {ocr_fraction}")
        self.ocr_prompts = read_prompts(ocr_dataset, split)
        pool = read_prompts(pickscore_dataset, split)
        if not self.ocr_prompts or not pool:
            raise ValueError("Both prompt sets must be non-empty")
        n_pickscore = int(round(len(self.ocr_prompts) * (1.0 - ocr_fraction) / ocr_fraction))
        chosen = np.random.default_rng(seed).choice(len(pool), size=n_pickscore, replace=n_pickscore > len(pool))
        self.pickscore_prompts = [pool[i] for i in sorted(chosen.tolist())]
        self.prompts = self.ocr_prompts + self.pickscore_prompts
        self.tasks = [OCR_TASK] * len(self.ocr_prompts) + [PICKSCORE_TASK] * len(self.pickscore_prompts)

    def composition(self):
        return {OCR_TASK: len(self.ocr_prompts), PICKSCORE_TASK: len(self.pickscore_prompts)}

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {"_dataset_index": idx, "task": self.tasks[idx]}}

    @staticmethod
    def collate_fn(examples):
        return [example["prompt"] for example in examples], [example["metadata"] for example in examples]


class ThreeTaskPromptDataset(Dataset):
    """OCR, PickScore and GenEval prompts in equal shares: the whole OCR set plus seeded draws of the same size from
    the other two, the same on every (re)start.

    Every item carries metadata["task"]; GenEval items also keep the scorer's metadata. Indices are unique across the
    parts, which keeps the rollout group ids unique.
    """

    def __init__(self, ocr_dataset, pickscore_dataset, geneval_dataset, seed=0, split="train"):
        ocr = read_prompts(ocr_dataset, split)
        pickscore = read_prompts(pickscore_dataset, split)
        with open(os.path.join(geneval_dataset, f"{split}_metadata.jsonl"), "r", encoding="utf-8") as f:
            geneval = [json.loads(line) for line in f]
        size = len(ocr)
        if not size or len(pickscore) < size or len(geneval) < size:
            raise ValueError(f"Each prompt set must hold at least the {size} OCR prompts")
        rng = np.random.default_rng(seed)

        def draw(pool):
            return [pool[i] for i in sorted(rng.choice(len(pool), size=size, replace=False).tolist())]

        self.items = (
            [(prompt, {"task": OCR_TASK}) for prompt in ocr]
            + [(prompt, {"task": PICKSCORE_TASK}) for prompt in draw(pickscore)]
            + [(meta["prompt"], {**meta, "task": GENEVAL_TASK}) for meta in draw(geneval)]
        )

    def composition(self):
        tasks = [metadata["task"] for _, metadata in self.items]
        return {task: tasks.count(task) for task in (OCR_TASK, PICKSCORE_TASK, GENEVAL_TASK)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        prompt, metadata = self.items[idx]
        return {"prompt": prompt, "metadata": {**metadata, "_dataset_index": idx}}

    collate_fn = MixedTaskPromptDataset.collate_fn
