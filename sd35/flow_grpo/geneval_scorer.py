import json
import os
from collections import defaultdict
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps


DEFAULT_MMDET_CONFIG = (
    "third_party/mmdetection/configs/"
    "mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"
)
DEFAULT_MASK2FORMER_CHECKPOINT = (
    "checkpoints/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth"
)
DEFAULT_CLIP_CHECKPOINT = (
    "checkpoints/geneval/ViT-L-14.pt"
)
DEFAULT_OBJECT_NAMES = Path(__file__).resolve().parent / "assets" / "geneval_object_names.txt"


class GenEvalScorer:
    """In-process GenEval evaluator for per-rank reward computation."""

    REQUIRED_KEYS = [
        "single_object",
        "two_object",
        "counting",
        "colors",
        "position",
        "color_attr",
    ]
    COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
    THRESHOLD = 0.3
    COUNTING_THRESHOLD = 0.9
    MAX_OBJECTS = 16
    NMS_THRESHOLD = 1.0
    POSITION_THRESHOLD = 0.1

    def __init__(
        self,
        device,
        mmdet_config=None,
        mask2former_checkpoint=None,
        clip_checkpoint=None,
        object_names_path=None,
        color_batch_size=16,
        color_num_workers=None,
    ):
        self.device = str(device)
        self.mmdet_config = mmdet_config or os.environ.get("GENEVAL_MMDET_CONFIG", DEFAULT_MMDET_CONFIG)
        self.mask2former_checkpoint = mask2former_checkpoint or os.environ.get(
            "GENEVAL_MASK2FORMER_CHECKPOINT",
            os.environ.get(
                "GENEVAL_MASK2FORMER_CKPT",
                os.path.join(
                    os.environ.get(
                        "GENEVAL_MASK2FORMER_DIR",
                        os.path.dirname(DEFAULT_MASK2FORMER_CHECKPOINT),
                    ),
                    os.path.basename(DEFAULT_MASK2FORMER_CHECKPOINT),
                ),
            ),
        )
        self.clip_checkpoint = clip_checkpoint or os.environ.get("GENEVAL_CLIP_CKPT", DEFAULT_CLIP_CHECKPOINT)
        self.object_names_path = Path(object_names_path or os.environ.get("GENEVAL_OBJECT_NAMES", DEFAULT_OBJECT_NAMES))
        self.color_batch_size = int(os.environ.get("GENEVAL_COLOR_BATCH_SIZE", color_batch_size))
        default_workers = 0 if color_num_workers is None else color_num_workers
        self.color_num_workers = int(os.environ.get("GENEVAL_COLOR_NUM_WORKERS", default_workers))
        if self.color_batch_size <= 0 or self.color_num_workers < 0:
            raise ValueError("GenEval color batch size must be positive and worker count nonnegative")
        self._color_classifiers = {}
        self._inference_lock = Lock()
        self._load_models()

    def _load_models(self):
        for name, path in (("GENEVAL_MMDET_CONFIG", self.mmdet_config),
                           ("GENEVAL_MASK2FORMER_CHECKPOINT", self.mask2former_checkpoint),
                           ("GENEVAL_CLIP_CKPT", self.clip_checkpoint),
                           ("GENEVAL_OBJECT_NAMES", self.object_names_path)):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Missing GenEval asset: {path}; set {name} (see README)")
        import torch
        from mmdet.apis import inference_detector, init_detector
        import open_clip
        from clip_benchmark.metrics import zeroshot_classification as zsc

        zsc.tqdm = lambda it, *args, **kwargs: it
        self.torch = torch
        self.inference_detector = inference_detector
        self.zsc = zsc

        self.object_detector = init_detector(
            self.mmdet_config,
            self.mask2former_checkpoint,
            device=self.device,
        )
        self.clip_model, _, self.transform = open_clip.create_model_and_transforms(
            "ViT-L-14",
            pretrained=self.clip_checkpoint,
            device=self.device,
            load_weights_only=False,
        )
        self.object_detector.eval().requires_grad_(False)
        self.clip_model.eval().requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        with self.object_names_path.open() as cls_file:
            self.classnames = [line.strip() for line in cls_file if line.strip()]

    def __call__(self, images, metadatas, only_strict=False):
        images = [self._ensure_pil(image) for image in images]
        metadatas = list(metadatas)
        if len(images) != len(metadatas):
            raise ValueError("GenEval requires one metadata record per image")
        # Reward futures share detector state and cached color classifiers.
        with self._inference_lock, self.torch.no_grad():
            results = self._evaluate_images(images, metadatas, only_strict=only_strict)
        return self._summarize(results)

    @staticmethod
    def _ensure_pil(image):
        if isinstance(image, Image.Image):
            # Resolve orientation once so detector boxes/masks and CLIP crops
            # refer to the same pixels, including externally supplied photos.
            return ImageOps.exif_transpose(image).convert("RGB")
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.round(array).clip(0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")

    def _color_classification(self, image, bboxes, classname):
        if classname not in self._color_classifiers:
            self._color_classifiers[classname] = self.zsc.zero_shot_classifier(
                self.clip_model,
                self.tokenizer,
                self.COLORS,
                [
                    f"a photo of a {{c}} {classname}",
                    f"a photo of a {{c}}-colored {classname}",
                    "a photo of a {c} object",
                ],
                self.device,
            )
        clf = self._color_classifiers[classname]
        dataset = _ImageCrops(image, bboxes, self.transform)
        dataloader = self.torch.utils.data.DataLoader(
            dataset,
            batch_size=self.color_batch_size,
            num_workers=self.color_num_workers,
            # DataLoader draws a worker seed even with num_workers=0. Keep
            # asynchronous color scoring out of the training RNG stream.
            generator=self.torch.Generator().manual_seed(0),
        )
        with self.torch.no_grad():
            pred, _ = self.zsc.run_classification(self.clip_model, clf, dataloader, self.device)
        return [self.COLORS[index.item()] for index in pred.argmax(1)]

    @staticmethod
    def _compute_iou(box_a, box_b):
        area_fn = lambda box: max(box[2] - box[0] + 1, 0) * max(box[3] - box[1] + 1, 0)
        i_area = area_fn([
            max(box_a[0], box_b[0]),
            max(box_a[1], box_b[1]),
            min(box_a[2], box_b[2]),
            min(box_a[3], box_b[3]),
        ])
        u_area = area_fn(box_a) + area_fn(box_b) - i_area
        return i_area / u_area if u_area else 0

    def _relative_position(self, obj_a, obj_b):
        boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
        center_a, center_b = boxes.mean(axis=-2)
        dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
        offset = center_a - center_b
        revised_offset = np.maximum(
            np.abs(offset) - self.POSITION_THRESHOLD * (dim_a + dim_b),
            0,
        ) * np.sign(offset)
        if np.all(np.abs(revised_offset) < 1e-3):
            return set()
        dx, dy = revised_offset / np.linalg.norm(offset)
        relations = set()
        if dx < -0.5:
            relations.add("left of")
        if dx > 0.5:
            relations.add("right of")
        if dy < -0.5:
            relations.add("above")
        if dy > 0.5:
            relations.add("below")
        return relations

    def _evaluate_binary(self, image, objects, metadata):
        correct = True
        reason = []
        matched_groups = []
        for req in metadata.get("include", []):
            classname = req["class"]
            matched = True
            found_objects = objects.get(classname, [])[: req["count"]]
            if len(found_objects) < req["count"]:
                correct = matched = False
                reason.append(f"expected {classname}>={req['count']}, found {len(found_objects)}")
            else:
                if "color" in req:
                    colors = self._color_classification(image, found_objects, classname)
                    if colors.count(req["color"]) < req["count"]:
                        correct = matched = False
                        reason.append(
                            f"expected {req['color']} {classname}>={req['count']}, found "
                            f"{colors.count(req['color'])} {req['color']}; and "
                            + ", ".join(f"{colors.count(c)} {c}" for c in self.COLORS if c in colors)
                        )
                if "position" in req and matched:
                    expected_rel, target_group = req["position"]
                    if matched_groups[target_group] is None:
                        correct = matched = False
                        reason.append(f"no target for {classname} to be {expected_rel}")
                    else:
                        for obj in found_objects:
                            for target_obj in matched_groups[target_group]:
                                true_rels = self._relative_position(obj, target_obj)
                                if expected_rel not in true_rels:
                                    correct = matched = False
                                    reason.append(
                                        f"expected {classname} {expected_rel} target, found "
                                        f"{' and '.join(true_rels)} target"
                                    )
                                    break
                            if not matched:
                                break
            matched_groups.append(found_objects if matched else None)
        for req in metadata.get("exclude", []):
            classname = req["class"]
            if len(objects.get(classname, [])) >= req["count"]:
                correct = False
                reason.append(f"expected {classname}<{req['count']}, found {len(objects[classname])}")
        return correct, "\n".join(reason)

    def _evaluate_reward(self, image, objects, metadata):
        correct = True
        reason = []
        rewards = []
        matched_groups = []
        for req in metadata.get("include", []):
            classname = req["class"]
            matched = True
            found_objects = objects.get(classname, [])
            rewards.append(1 - abs(req["count"] - len(found_objects)) / req["count"])
            if len(found_objects) != req["count"]:
                correct = matched = False
                reason.append(f"expected {classname}=={req['count']}, found {len(found_objects)}")
                if "color" in req or "position" in req:
                    rewards.append(0.0)
            else:
                if "color" in req:
                    colors = self._color_classification(image, found_objects, classname)
                    rewards.append(1 - abs(req["count"] - colors.count(req["color"])) / req["count"])
                    if colors.count(req["color"]) != req["count"]:
                        correct = matched = False
                        reason.append(
                            f"expected {req['color']} {classname}>={req['count']}, found "
                            f"{colors.count(req['color'])} {req['color']}; and "
                            + ", ".join(f"{colors.count(c)} {c}" for c in self.COLORS if c in colors)
                        )
                if "position" in req and matched:
                    expected_rel, target_group = req["position"]
                    if matched_groups[target_group] is None:
                        correct = matched = False
                        reason.append(f"no target for {classname} to be {expected_rel}")
                        rewards.append(0.0)
                    else:
                        for obj in found_objects:
                            for target_obj in matched_groups[target_group]:
                                true_rels = self._relative_position(obj, target_obj)
                                if expected_rel not in true_rels:
                                    correct = matched = False
                                    reason.append(
                                        f"expected {classname} {expected_rel} target, found "
                                        f"{' and '.join(true_rels)} target"
                                    )
                                    rewards.append(0.0)
                                    break
                            if not matched:
                                break
                        rewards.append(1.0)
            matched_groups.append(found_objects if matched else None)
        reward = sum(rewards) / len(rewards) if rewards else 0
        return correct, reward, "\n".join(reason)

    def _evaluate_images(self, images, metadatas, only_strict):
        # MMDetection 2.x treats ndarray inputs as BGR, like its file loader.
        # Keep the original RGB PIL images for CLIP's color classification.
        detector_images = [np.asarray(image)[:, :, ::-1].copy() for image in images]
        detections = self.inference_detector(self.object_detector, detector_images)
        ret = []
        for result, image_pil, metadata in zip(detections, images, metadatas):
            bbox = result[0] if isinstance(result, tuple) else result
            segm = result[1] if isinstance(result, tuple) and len(result) > 1 else None
            image = image_pil
            detected = {}
            confidence_threshold = self.THRESHOLD if metadata["tag"] != "counting" else self.COUNTING_THRESHOLD
            for index, classname in enumerate(self.classnames):
                ordering = np.argsort(bbox[index][:, 4])[::-1]
                ordering = ordering[bbox[index][ordering, 4] > confidence_threshold]
                ordering = ordering[: self.MAX_OBJECTS].tolist()
                detected[classname] = []
                while ordering:
                    max_obj = ordering.pop(0)
                    detected[classname].append((bbox[index][max_obj], None if segm is None else segm[index][max_obj]))
                    ordering = [
                        obj
                        for obj in ordering
                        if self.NMS_THRESHOLD == 1
                        or self._compute_iou(bbox[index][max_obj], bbox[index][obj]) < self.NMS_THRESHOLD
                    ]
                if not detected[classname]:
                    del detected[classname]
            is_strict_correct, score, reason = self._evaluate_reward(image, detected, metadata)
            is_correct = False if only_strict else self._evaluate_binary(image, detected, metadata)[0]
            ret.append({
                "tag": metadata["tag"],
                "prompt": metadata["prompt"],
                "correct": is_correct,
                "strict_correct": is_strict_correct,
                "score": score,
                "reason": reason,
                "metadata": json.dumps(metadata),
                "details": json.dumps({key: [box.tolist() for box, _ in value] for key, value in detected.items()}),
            })
        return ret

    def _summarize(self, results):
        scores = []
        rewards = []
        strict_rewards = []
        grouped_rewards = defaultdict(list)
        grouped_strict_rewards = defaultdict(list)
        for result in results:
            strict_rewards.append(1.0 if result["strict_correct"] else 0.0)
            scores.append(result["score"])
            rewards.append(1.0 if result["correct"] else 0.0)
            tag = result["tag"]
            for key in self.REQUIRED_KEYS:
                if key != tag:
                    grouped_strict_rewards[key].append(-10.0)
                    grouped_rewards[key].append(-10.0)
                else:
                    grouped_strict_rewards[tag].append(1.0 if result["strict_correct"] else 0.0)
                    grouped_rewards[tag].append(1.0 if result["correct"] else 0.0)
        return scores, rewards, strict_rewards, dict(grouped_rewards), dict(grouped_strict_rewards)


class _ImageCrops:
    def __init__(self, image, objects, transform):
        self._image = image.convert("RGB")
        self._blank = Image.new("RGB", image.size, color="#999")
        self._objects = objects
        self._transform = transform

    def __len__(self):
        return len(self._objects)

    def __getitem__(self, index):
        box, mask = self._objects[index]
        if mask is not None:
            assert tuple(self._image.size[::-1]) == tuple(mask.shape), (index, self._image.size[::-1], mask.shape)
            image = Image.composite(self._image, self._blank, Image.fromarray(mask))
        else:
            image = self._image
        image = image.crop(box[:4])
        return self._transform(image), 0
