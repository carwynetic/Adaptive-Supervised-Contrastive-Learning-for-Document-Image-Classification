from __future__ import annotations

import io
import json
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import Compose
from torchvision.transforms import functional as TF
from transformers import LayoutLMv3Processor


UNICODE_REPLACEMENTS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u00ab": '"',
    "\u00bb": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00a0": " ",
})
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
PUNCT_ONLY_RE = re.compile(r"^[^A-Za-z0-9]+$")
EMPTY_SENTINELS = {
    "document has no words/ error",
    "document has no words / error",
    "document has no words",
}


def normalize_ocr_word(word: str) -> str:
    cleaned = str(word).translate(UNICODE_REPLACEMENTS)
    cleaned = CONTROL_CHARS_RE.sub("", cleaned).strip()
    return cleaned


def clean_ocr_words_and_boxes(
    words: Sequence[str],
    boxes: Sequence[Sequence[int]],
    speckle_max_size: int = 5,
) -> Tuple[List[str], List[List[int]], Dict[str, int]]:
    stats = {"empty_sentinel": 0, "unicode_norm": 0, "speckle_dropped": 0}
    if not words or not boxes:
        return [], [], stats

    if len(words) == 1:
        w0_low = str(words[0]).strip().lower()
        if w0_low in EMPTY_SENTINELS or (w0_low == "empty" and list(boxes[0][:4]) == [0, 0, 1000, 1000]):
            stats["empty_sentinel"] = 1
            return [], [], stats

    clean_words: List[str] = []
    clean_boxes: List[List[int]] = []
    for raw_w, b in zip(words, boxes):
        if len(b) < 4:
            continue
        raw_s = str(raw_w).strip()
        if raw_s.lower() in EMPTY_SENTINELS:
            stats["empty_sentinel"] = 1
            return [], [], stats

        w_str = normalize_ocr_word(raw_s)
        if not w_str:
            continue
        if w_str != raw_s:
            stats["unicode_norm"] += 1

        x0 = max(0, min(1000, int(b[0])))
        y0 = max(0, min(1000, int(b[1])))
        x1 = max(x0, min(1000, int(b[2])))
        y1 = max(y0, min(1000, int(b[3])))

        if (x1 - x0) <= speckle_max_size and (y1 - y0) <= speckle_max_size and PUNCT_ONLY_RE.match(w_str):
            stats["speckle_dropped"] += 1
            continue

        clean_words.append(w_str)
        clean_boxes.append([x0, y0, x1, y1])

    return clean_words, clean_boxes, stats


def preprocess_rvl_dataset(
    src_path: Union[str, Path],
    dst_dir: Union[str, Path],
    image_size: int = 224,
    force: bool = False,
) -> Dict[str, Any]:
    src = Path(src_path)
    dst = Path(dst_dir)
    meta_file = dst / "preprocess_meta.json"
    if not force and meta_file.exists() and (dst / "ocr_cache" / "train.jsonl").exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    (dst / "ocr_cache").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)

    is_zip = src.is_file() and src.suffix.lower() == ".zip"
    summary: Dict[str, Any] = {
        "source": str(src),
        "image_size": int(image_size),
        "resample": "BILINEAR",
        "splits": {},
    }

    if is_zip:
        zf = zipfile.ZipFile(src, "r")
        names = zf.namelist()
        prefix = ""
        for n in names:
            if n.endswith("ocr_cache/train.jsonl"):
                prefix = n[: -len("ocr_cache/train.jsonl")]
                break
        if not any(n.endswith("ocr_cache/train.jsonl") for n in names):
            zf.close()
            raise FileNotFoundError(f"Could not find ocr_cache/train.jsonl inside {src}")

        def load_split_text(rel: str) -> str:
            return zf.read(prefix + rel).decode("utf-8")

        def load_split_image(rel: str) -> Image.Image:
            rel_norm = str(rel).replace("\\", "/")
            with Image.open(io.BytesIO(zf.read(prefix + rel_norm))) as im:
                return im.convert("RGB")
    else:
        zf = None
        base_dir = src
        if not (base_dir / "ocr_cache" / "train.jsonl").exists():
            nested = [p.parent.parent for p in base_dir.rglob("ocr_cache/train.jsonl")]
            if not nested:
                raise FileNotFoundError(f"Could not find ocr_cache/train.jsonl under {src}")
            base_dir = nested[0]

        def load_split_text(rel: str) -> str:
            return (base_dir / rel).read_text(encoding="utf-8")

        def load_split_image(rel: str) -> Image.Image:
            with Image.open(base_dir / rel) as im:
                return im.convert("RGB")

    try:
        for sp in ("train", "val", "test"):
            raw_lines = [l.strip() for l in load_split_text(f"ocr_cache/{sp}.jsonl").splitlines() if l.strip()]
            split_img_dir = dst / "images" / sp
            split_img_dir.mkdir(parents=True, exist_ok=True)

            empty_sentinels = 0
            empty_total = 0
            unicode_norm = 0
            speckles = 0
            out_records: List[str] = []
            out_labels: List[str] = []

            for idx, line in enumerate(raw_lines):
                rec = json.loads(line)
                clean_w, clean_b, st = clean_ocr_words_and_boxes(rec.get("words", []), rec.get("boxes", []))
                empty_sentinels += st["empty_sentinel"]
                unicode_norm += st["unicode_norm"]
                speckles += st["speckle_dropped"]
                if not clean_w:
                    empty_total += 1

                img_rgb = load_split_image(rec["image_path"])
                if image_size > 0 and img_rgb.size != (image_size, image_size):
                    img_rgb = img_rgb.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)

                rel_img_for_lbl = f"{sp}/{idx:05d}.png"
                rel_img_path = f"images/{rel_img_for_lbl}"
                img_rgb.save(dst / rel_img_path, format="PNG")

                clean_rec = {
                    "id": int(rec.get("id", idx)),
                    "image_path": rel_img_path,
                    "label": int(rec["label"]),
                    "words": clean_w,
                    "boxes": clean_b,
                }
                out_records.append(json.dumps(clean_rec, ensure_ascii=False))
                out_labels.append(f"{rel_img_for_lbl} {int(rec['label'])}")

            (dst / "ocr_cache" / f"{sp}.jsonl").write_text("\n".join(out_records) + "\n", encoding="utf-8")
            (dst / "labels" / f"{sp}.txt").write_text("\n".join(out_labels) + "\n", encoding="utf-8")
            summary["splits"][sp] = {
                "num_samples": len(raw_lines),
                "empty_sentinels_cleaned": empty_sentinels,
                "empty_ocr_total": empty_total,
                "unicode_words_normalized": unicode_norm,
                "speckle_boxes_removed": speckles,
            }
    finally:
        if zf is not None:
            zf.close()

    meta_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def read_image(img_path: Union[Path, str], target_size: Optional[int] = 224) -> torch.Tensor:
    with Image.open(Path(img_path)) as img:
        img_rgb = img.convert("RGB")
        if target_size is not None and target_size > 0 and img_rgb.size != (target_size, target_size):
            img_rgb = img_rgb.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)
        return TF.pil_to_tensor(img_rgb)


class RandomBrightness:

    def __init__(self, min_ratio: float = 0.85, max_ratio: float = 1.15) -> None:
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        ratio = random.uniform(self.min_ratio, self.max_ratio)
        return TF.adjust_brightness(img, ratio)


class RandomGaussianBlur:

    def __init__(self, p: float = 0.4, sigma: Tuple[float, float] = (0.1, 1.2)) -> None:
        self.p = float(p)
        self.sigma = (float(sigma[0]), float(sigma[1]))

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or random.random() > self.p:
            return img
        _, h, w = img.shape
        k = max(3, min(5, int(round(0.02 * min(h, w))) | 1))
        sigma_val = random.uniform(self.sigma[0], self.sigma[1])
        return TF.gaussian_blur(img, kernel_size=[k, k], sigma=[sigma_val, sigma_val])


class GaussianNoise:

    def __init__(self, mean: float = 0.0, std: float = 5.0) -> None:
        self.mean = float(mean)
        self.std = float(std)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0:
            return img
        noise = torch.randn_like(img.float()) * self.std + self.mean
        if img.dtype == torch.uint8:
            return (img.float() + noise).clamp(0, 255).to(torch.uint8)
        return (img.float() + noise).clamp(0.0, 1.0).to(img.dtype)


class RandomErase:

    def __init__(
        self,
        p: float = 0.25,
        scale: Tuple[float, float] = (0.02, 0.18),
        ratio: Tuple[float, float] = (0.3, 3.3),
    ) -> None:
        self.p = float(p)
        self.scale = scale
        self.ratio = ratio

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or random.random() > self.p:
            return img
        c, h, w = img.shape
        area = h * w
        target_area = random.uniform(self.scale[0], self.scale[1]) * area
        aspect_ratio = random.uniform(self.ratio[0], self.ratio[1])

        h_erase = max(1, min(int(np.sqrt(target_area / aspect_ratio)), h))
        w_erase = max(1, min(int(target_area / max(1, h_erase)), w))
        top = random.randint(0, h - h_erase)
        left = random.randint(0, w - w_erase)

        fill_val = img.reshape(c, -1).median(dim=1).values.view(c, 1, 1)
        out = img.clone()
        out[:, top : top + h_erase, left : left + w_erase] = fill_val
        return out


def get_transforms(
    brightness_range: Tuple[float, float] = (0.85, 1.15),
    p_blur: float = 0.4,
    blur_sigma: Tuple[float, float] = (0.1, 1.2),
    noise_std: float = 5.0,
    p_erase: float = 0.25,
) -> Compose:
    return Compose([
        RandomBrightness(min_ratio=brightness_range[0], max_ratio=brightness_range[1]),
        RandomGaussianBlur(p=p_blur, sigma=blur_sigma),
        GaussianNoise(mean=0.0, std=noise_std),
        RandomErase(p=p_erase),
    ])


class PKBatchSampler(Sampler[List[int]]):

    def __init__(self, labels: Sequence[int], p: int = 16, k: int = 2, seed: int = 42) -> None:
        self.labels = [int(y) for y in labels]
        self.class_to_indices: Dict[int, List[int]] = {}
        for idx, lbl in enumerate(self.labels):
            self.class_to_indices.setdefault(lbl, []).append(idx)
        self.classes = sorted(self.class_to_indices.keys())
        self.p = max(1, min(int(p), len(self.classes))) if self.classes else 1
        self.k = max(1, int(k))
        self.batch_size = self.p * self.k
        self.seed = int(seed)
        self.epoch = 0
        self.num_batches = max(1, len(self.labels) // max(1, self.batch_size)) if self.labels else 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(0, int(epoch))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        if not self.classes:
            return

        pools: Dict[int, List[int]] = {}
        for c in self.classes:
            idxs = list(self.class_to_indices[c])
            rng.shuffle(idxs)
            pools[c] = idxs

        class_order = list(self.classes)
        rng.shuffle(class_order)
        for _ in range(self.num_batches):
            if len(class_order) < self.p:
                refill = list(self.classes)
                rng.shuffle(refill)
                class_order.extend(refill)
            chosen_classes = class_order[: self.p]
            class_order = class_order[self.p :]

            batch: List[int] = []
            for c in chosen_classes:
                src = self.class_to_indices[c]
                if len(pools[c]) < self.k:
                    refill = list(src)
                    rng.shuffle(refill)
                    pools[c].extend(refill)
                while len(pools[c]) < self.k:
                    pools[c].append(rng.choice(src))
                batch.extend(pools[c][: self.k])
                pools[c] = pools[c][self.k :]
            yield batch


def get_smooth_labels(
    labels: torch.Tensor,
    classid_list: Union[int, Sequence[int]] = 16,
    smoothing_coeff: float = 0.01,
) -> torch.Tensor:
    classes = list(range(classid_list)) if isinstance(classid_list, int) else list(classid_list)
    num_classes = len(classes)
    label_pos = 1.0 - float(smoothing_coeff)
    label_neg = float(smoothing_coeff) / max(1, num_classes - 1)
    targets = torch.full(
        (labels.shape[0], num_classes),
        fill_value=label_neg,
        dtype=torch.float32,
        device=labels.device,
    )
    if classes == list(range(num_classes)):
        targets.scatter_(1, labels.long().view(-1, 1), label_pos)
    else:
        for j, lbl in enumerate(labels.tolist()):
            if lbl in classes:
                targets[j, classes.index(lbl)] = label_pos
    return targets


class RVLCDIPCachedDataset(Dataset):

    LABEL_NAMES: List[str] = [
        "letter", "form", "email", "handwritten", "advertisement",
        "scientific report", "scientific publication", "specification",
        "file folder", "news article", "budget", "invoice",
        "presentation", "questionnaire", "resume", "memo",
    ]

    def __init__(
        self,
        data_dir: Union[Path, str],
        split: str = "train",
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        is_contrastive: bool = False,
        n_views: int = 2,
        bbox_jitter: int = 0,
        preload_images: bool = True,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.is_contrastive = bool(is_contrastive)
        self.n_views = max(2, int(n_views))
        self.bbox_jitter = max(0, int(bbox_jitter))
        self.image_size = int(image_size)

        cache_path = self.data_dir / "ocr_cache" / f"{split}.jsonl"
        if not cache_path.exists():
            raise FileNotFoundError(f"Cached OCR file not found: {cache_path}")

        self.records: List[Dict[str, Any]] = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    clean_w, clean_b, _ = clean_ocr_words_and_boxes(rec.get("words", []), rec.get("boxes", []))
                    rec["words"] = clean_w
                    rec["boxes"] = clean_b
                    self.records.append(rec)

        self.cached_images: Optional[List[torch.Tensor]] = None
        if preload_images and self.records:
            self.cached_images = [
                read_image(self.resolve_image_path(r["image_path"]), target_size=self.image_size)
                for r in self.records
            ]

    def __len__(self) -> int:
        return len(self.records)

    def resolve_image_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if (p.is_absolute() and p.exists()) else (self.data_dir / p)

    def jitter_boxes(self, boxes: List[List[int]]) -> List[List[int]]:
        if not boxes or self.bbox_jitter <= 0:
            return boxes
        deltas = torch.randint(-self.bbox_jitter, self.bbox_jitter + 1, (len(boxes), 4)).tolist()
        out: List[List[int]] = []
        for (bx0, by0, bx1, by1), (dx0, dy0, dx1, dy1) in zip(boxes, deltas):
            nx0 = max(0, min(1000, int(bx0) + int(dx0)))
            ny0 = max(0, min(1000, int(by0) + int(dy0)))
            nx1 = max(nx0, min(1000, int(bx1) + int(dx1)))
            ny1 = max(ny0, min(1000, int(by1) + int(dy1)))
            out.append([nx0, ny0, nx1, ny1])
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        if self.cached_images is not None:
            tensor_img = self.cached_images[idx]
        else:
            tensor_img = read_image(self.resolve_image_path(rec["image_path"]), target_size=self.image_size)

        words = rec["words"]
        boxes = rec["boxes"]
        label = int(rec["label"])

        if self.is_contrastive:
            views = tuple(
                self.transform(tensor_img) if self.transform is not None else tensor_img.clone()
                for _ in range(self.n_views)
            )
            sample: Dict[str, Any] = {
                "views": views,
                "words": words,
                "boxes": boxes,
                "label": label,
            }
            if self.bbox_jitter > 0:
                sample["view_boxes"] = tuple(self.jitter_boxes(boxes) for _ in range(self.n_views))
            return sample

        img_t = self.transform(tensor_img) if self.transform is not None else tensor_img
        return {
            "image": img_t,
            "words": words,
            "boxes": boxes,
            "label": label,
        }


class MultimodalCollator:

    def __init__(
        self,
        processor: Optional[Any] = None,
        config_dir: Optional[Union[str, Path]] = None,
        max_length: int = 512,
        token_mask_prob: float = 0.0,
    ) -> None:
        self.max_length = int(max_length)
        self.token_mask_prob = max(0.0, min(0.5, float(token_mask_prob)))
        if processor is not None:
            self.processor = processor
        else:
            default_cfg = (
                Path(config_dir)
                if config_dir is not None
                else Path(__file__).resolve().parents[1] / "configs" / "layoutlmv3-base"
            )
            self.processor = LayoutLMv3Processor.from_pretrained(
                str(default_cfg),
                apply_ocr=False,
                local_files_only=True,
            )
        self.tokenizer = self.processor.tokenizer
        self.mask_token_id = int(getattr(self.tokenizer, "mask_token_id", 50264))
        self.special_token_ids = {
            int(getattr(self.tokenizer, "cls_token_id", 0)),
            int(getattr(self.tokenizer, "pad_token_id", 1)),
            int(getattr(self.tokenizer, "sep_token_id", 2)),
        }

    def images_to_pixel_values(self, images: List[Any]) -> torch.Tensor:
        if images and isinstance(images[0], torch.Tensor) and images[0].shape == (3, 224, 224):
            stacked = torch.stack(images, dim=0).float()
            return (stacked / 255.0 - 0.5) / 0.5
        pil_imgs = [TF.to_pil_image(im).convert("RGB") if isinstance(im, torch.Tensor) else im for im in images]
        enc = self.processor.image_processor(images=pil_imgs, apply_ocr=False, return_tensors="pt")
        return enc["pixel_values"]

    def apply_token_masking(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.token_mask_prob <= 0.0:
            return input_ids
        out = input_ids.clone()
        eligible = torch.ones_like(out, dtype=torch.bool)
        for sid in self.special_token_ids:
            eligible &= out != sid
        mask_draw = (torch.rand(out.shape) < self.token_mask_prob) & eligible
        out[mask_draw] = self.mask_token_id
        return out

    def encode_view(
        self,
        images: List[Any],
        words_list: List[List[str]],
        boxes_list: List[List[List[int]]],
        apply_mask: bool = False,
    ) -> Dict[str, torch.Tensor]:
        tok_enc = self.tokenizer(
            text=words_list,
            boxes=boxes_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = self.apply_token_masking(tok_enc["input_ids"]) if apply_mask else tok_enc["input_ids"]
        pixel_values = self.images_to_pixel_values(images)
        return {
            "input_ids": input_ids,
            "attention_mask": tok_enc["attention_mask"],
            "bbox": tok_enc["bbox"],
            "pixel_values": pixel_values,
        }

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = [item for item in batch if item]
        if not batch:
            return {}

        labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
        words_list = [item["words"] for item in batch]

        if "views" in batch[0]:
            n_views = len(batch[0]["views"])
            encoded_views = []
            for v_idx in range(n_views):
                v_boxes = [
                    item["view_boxes"][v_idx] if "view_boxes" in item else item["boxes"]
                    for item in batch
                ]
                encoded_views.append(
                    self.encode_view(
                        [item["views"][v_idx] for item in batch],
                        words_list,
                        v_boxes,
                        apply_mask=(self.token_mask_prob > 0.0),
                    )
                )
            return {
                "views": encoded_views,
                "labels": labels,
            }

        boxes_list = [item["boxes"] for item in batch]
        out = self.encode_view([item["image"] for item in batch], words_list, boxes_list, apply_mask=False)
        out["labels"] = labels
        return out
