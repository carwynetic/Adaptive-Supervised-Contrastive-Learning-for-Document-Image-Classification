from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_processing.data_processing import clean_ocr_words_and_boxes
from model.modules.ocr_pytesseract import TesseractOCR


DOCLAYNET_CLASSES: List[str] = [
    "financial_reports",
    "government_tenders",
    "laws_and_regulations",
    "manuals",
    "patents",
    "scientific_articles",
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _normalize_class_name(raw_name: str) -> str:
    return str(raw_name).strip().lower().replace("/", "_").replace(" ", "_")


def _normalize_split_name(raw_split: str) -> str:
    key = str(raw_split).strip().lower()
    if key in {"val", "valid", "validation", "dev"}:
        return "val"
    if key in {"train", "test"}:
        return key
    return "unknown"


def _interleave_by_label(items: Sequence[Tuple[Path, int]]) -> List[Tuple[Path, int]]:
    buckets: Dict[int, List[Tuple[Path, int]]] = {}
    for item in items:
        lbl = int(item[1])
        buckets.setdefault(lbl, []).append(item)
    ordered_labels = sorted(buckets.keys())
    interleaved: List[Tuple[Path, int]] = []
    max_len = max((len(buckets[l]) for l in ordered_labels), default=0)
    for pos in range(max_len):
        for lbl in ordered_labels:
            if pos < len(buckets[lbl]):
                interleaved.append(buckets[lbl][pos])
    return interleaved


def _load_existing_cache(cache_file: Path) -> Dict[int, Dict[str, Any]]:
    done: Dict[int, Dict[str, Any]] = {}
    if not cache_file.exists():
        return done
    with open(cache_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[int(rec["id"])] = rec
            except Exception:
                continue
    return done


def _scan_existing_files_by_folder(source_dir: Path) -> Dict[str, Dict[str, Path]]:
    existing: Dict[str, Dict[str, Path]] = {}
    if not source_dir.exists():
        return existing
    with os.scandir(source_dir) as top_it:
        for entry in top_it:
            if not entry.is_dir():
                continue
            cls_files: Dict[str, Path] = {}
            with os.scandir(entry.path) as sub_it:
                for f_entry in sub_it:
                    if f_entry.is_file() and Path(f_entry.name).suffix.lower() in IMAGE_EXTS:
                        cls_files[f_entry.name] = Path(f_entry.path)
            existing[entry.name] = cls_files
    return existing


def _collect_source_items(
    source_dir: Path,
) -> Tuple[Dict[str, Dict[str, List[Path]]], Dict[str, int]]:
    labels_jsonl = source_dir / "labels.jsonl"
    on_disk = _scan_existing_files_by_folder(source_dir)
    by_class_split: Dict[str, Dict[str, List[Path]]] = {}

    if labels_jsonl.exists():
        with open(labels_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cls_name = _normalize_class_name(rec.get("doc_category") or rec.get("label") or rec.get("folder", ""))
                if not cls_name:
                    continue
                rel_img = str(rec["image_path"]).replace("\\", "/")
                rel_parts = rel_img.split("/")
                if len(rel_parts) >= 2:
                    folder_name, file_name = rel_parts[-2], rel_parts[-1]
                    img_path = on_disk.get(folder_name, {}).get(file_name)
                else:
                    img_path = source_dir / rel_img
                    if not img_path.exists():
                        img_path = None
                if img_path is None:
                    continue
                sp = _normalize_split_name(rec.get("original_split", ""))
                if sp == "unknown":
                    stem_prefix = Path(rel_img).name.split("_", 1)[0].lower()
                    sp = _normalize_split_name(stem_prefix)
                by_class_split.setdefault(cls_name, {}).setdefault(sp, []).append(img_path)
    else:
        for folder_name, cls_files in sorted(on_disk.items()):
            cls_name = _normalize_class_name(folder_name)
            if cls_name not in DOCLAYNET_CLASSES:
                continue
            for file_name, img_path in sorted(cls_files.items()):
                stem_prefix = file_name.split("_", 1)[0].lower()
                sp = _normalize_split_name(stem_prefix)
                by_class_split.setdefault(cls_name, {}).setdefault(sp, []).append(img_path)

    ordered_classes = [c for c in DOCLAYNET_CLASSES if c in by_class_split] + sorted(
        c for c in by_class_split if c not in DOCLAYNET_CLASSES
    )
    class_to_id = {cls_name: idx for idx, cls_name in enumerate(ordered_classes)}
    for cls_name in ordered_classes:
        for sp, paths in by_class_split[cls_name].items():
            by_class_split[cls_name][sp] = sorted(paths, key=lambda p: p.as_posix())
    return by_class_split, class_to_id


def _sample_and_split(
    by_class_split: Dict[str, Dict[str, List[Path]]],
    class_to_id: Dict[str, int],
    samples_per_class: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    respect_original_split: bool = True,
) -> Dict[str, List[Tuple[Path, int]]]:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if ratio_sum <= 0:
        raise ValueError("Sum of split ratios must be positive.")

    n_train = int(round(samples_per_class * (train_ratio / ratio_sum)))
    n_val = int(round(samples_per_class * (val_ratio / ratio_sum)))
    n_test = samples_per_class - n_train - n_val
    if min(n_train, n_val, n_test) < 0:
        raise ValueError(f"Invalid split counts: train={n_train}, val={n_val}, test={n_test}")

    missing_classes = [c for c in DOCLAYNET_CLASSES if c not in by_class_split]
    if missing_classes:
        avail = {
            c: {sp: len(paths) for sp, paths in sp_map.items()}
            for c, sp_map in by_class_split.items()
        }
        raise ValueError(
            f"Missing DocLayNet classes on disk: {missing_classes}. "
            f"Available on-disk files by class/split: {avail}"
        )

    rng = random.Random(seed)
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    target_counts = {"train": n_train, "val": n_val, "test": n_test}

    if respect_original_split:
        shortages = []
        for cls_name in class_to_id:
            sp_map = by_class_split[cls_name]
            for sp, need in target_counts.items():
                have = len(sp_map.get(sp, []))
                if have < need:
                    shortages.append(f"{cls_name}[{sp}]={have}<{need}")
        if shortages:
            raise ValueError(
                "Insufficient on-disk images for --respect_original_split: "
                + ", ".join(shortages)
                + ". Wait for Drive sync to finish or pass --no-respect_original_split."
            )

    for cls_name, lbl_id in class_to_id.items():
        sp_map = by_class_split[cls_name]
        if respect_original_split:
            for sp, need in target_counts.items():
                pool = sp_map.get(sp, [])
                chosen = rng.sample(pool, need)
                splits[sp].extend((p, lbl_id) for p in chosen)
        else:
            all_paths = sorted(
                (p for paths in sp_map.values() for p in paths),
                key=lambda p: p.as_posix(),
            )
            if len(all_paths) < samples_per_class:
                raise ValueError(
                    f"Class '{cls_name}' only has {len(all_paths)} images (< {samples_per_class})."
                )
            sampled = rng.sample(all_paths, samples_per_class)
            rng.shuffle(sampled)
            splits["train"].extend((p, lbl_id) for p in sampled[:n_train])
            splits["val"].extend((p, lbl_id) for p in sampled[n_train : n_train + n_val])
            splits["test"].extend((p, lbl_id) for p in sampled[n_train + n_val : n_train + n_val + n_test])

    for sp in ("train", "val", "test"):
        splits[sp] = _interleave_by_label(splits[sp])
    return splits


def _process_one(
    idx: int,
    src_path: Path,
    label: int,
    split_name: str,
    out_root: Path,
    image_size: int,
    ocr_engine: Optional[TesseractOCR],
    existing_rec: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, int], bool]:
    rel_img_for_labels = f"{split_name}/{idx:05d}.png"
    rel_img_path = f"images/{rel_img_for_labels}"
    full_img_path = out_root / rel_img_path

    if not src_path.exists():
        raise FileNotFoundError(f"Missing source image: {src_path}")

    with Image.open(src_path) as im:
        pil_rgb = im.convert("RGB")

    if existing_rec is None:
        assert ocr_engine is not None
        raw_words, raw_boxes = ocr_engine.extract_words_and_boxes(pil_rgb)
        words, boxes, stats = clean_ocr_words_and_boxes(raw_words, raw_boxes)
        record = {
            "id": idx,
            "image_path": rel_img_path,
            "label": int(label),
            "words": words,
            "boxes": boxes,
        }
        needs_cache_write = True
    else:
        record = existing_rec
        stats = {"empty_sentinel": 0, "unicode_norm": 0, "speckle_dropped": 0}
        needs_cache_write = False

    if not full_img_path.exists():
        img_to_save = pil_rgb
        if image_size > 0 and img_to_save.size != (image_size, image_size):
            img_to_save = img_to_save.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
        img_to_save.save(full_img_path, format="PNG")

    return record, stats, needs_cache_write


def prepare_doclaynet_subset(
    source_dir: Path,
    output_dir: Path,
    samples_per_class: int = 100,
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    test_ratio: float = 0.25,
    seed: int = 42,
    respect_original_split: bool = True,
    image_size: int = 224,
    num_workers: int = 4,
    tesseract_cmd: Optional[str] = None,
    lang: str = "eng",
    tesseract_config: str = "",
    force: bool = False,
) -> Dict[str, Any]:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    by_class_split, class_to_id = _collect_source_items(source_dir)
    if not by_class_split:
        raise FileNotFoundError(f"No DocLayNet images found in {source_dir}")

    splits_data = _sample_and_split(
        by_class_split=by_class_split,
        class_to_id=class_to_id,
        samples_per_class=samples_per_class,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        respect_original_split=respect_original_split,
    )

    meta_file = output_dir / "preprocess_meta.json"
    if not force and meta_file.exists():
        try:
            prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            prev_sig = (
                prev_meta.get("samples_per_class"),
                prev_meta.get("seed"),
                prev_meta.get("respect_original_split"),
                prev_meta.get("image_size"),
                prev_meta.get("split_ratios"),
            )
            curr_sig = (
                int(samples_per_class),
                int(seed),
                bool(respect_original_split),
                int(image_size),
                [float(train_ratio), float(val_ratio), float(test_ratio)],
            )
            if prev_meta.get("split_ratios") is not None and prev_sig != curr_sig:
                raise ValueError(
                    f"Existing {meta_file} has different subset settings {prev_sig} vs {curr_sig}. Pass --force to rebuild."
                )
        except json.JSONDecodeError:
            pass

    images_root = output_dir / "images"
    labels_root = output_dir / "labels"
    ocr_root = output_dir / "ocr_cache"
    if force:
        for d in (images_root, labels_root, ocr_root):
            if d.exists():
                shutil.rmtree(d)
        if meta_file.exists():
            meta_file.unlink()
    images_root.mkdir(parents=True, exist_ok=True)
    labels_root.mkdir(parents=True, exist_ok=True)
    ocr_root.mkdir(parents=True, exist_ok=True)

    ocr_engine = TesseractOCR(
        tesseract_cmd=tesseract_cmd,
        lang=lang,
        config=tesseract_config,
    )

    summary: Dict[str, Any] = {
        "source": str(source_dir),
        "samples_per_class": int(samples_per_class),
        "seed": int(seed),
        "respect_original_split": bool(respect_original_split),
        "split_ratios": [float(train_ratio), float(val_ratio), float(test_ratio)],
        "image_size": int(image_size),
        "resample": "BILINEAR",
        "ocr_engine": "tesseract",
        "class_to_id": class_to_id,
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        items = splits_data[split_name]
        split_img_dir = images_root / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)

        cache_file = ocr_root / f"{split_name}.jsonl"
        label_file = labels_root / f"{split_name}.txt"
        existing_records = _load_existing_cache(cache_file)

        label_lines: List[str] = []
        pending_items: List[Tuple[int, Path, int, Optional[Dict[str, Any]]]] = []
        for idx, (src_path, lbl_id) in enumerate(items):
            rel_img_for_labels = f"{split_name}/{idx:05d}.png"
            label_lines.append(f"{rel_img_for_labels} {lbl_id}")
            rec_ok = idx in existing_records and int(existing_records[idx].get("label", -1)) == int(lbl_id)
            img_ok = (output_dir / "images" / rel_img_for_labels).exists()
            if not rec_ok or not img_ok:
                pending_items.append((idx, src_path, lbl_id, existing_records[idx] if rec_ok else None))

        label_file.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        empty_sentinels = 0
        unicode_norm = 0
        speckles = 0

        if pending_items:
            with open(cache_file, "a", encoding="utf-8") as cf:
                with ThreadPoolExecutor(max_workers=max(1, num_workers)) as executor:
                    futures = [
                        executor.submit(
                            _process_one,
                            idx,
                            src_path,
                            lbl_id,
                            split_name,
                            output_dir,
                            image_size,
                            ocr_engine,
                            cached_rec,
                        )
                        for idx, src_path, lbl_id, cached_rec in pending_items
                    ]
                    for fut in tqdm(as_completed(futures), total=len(futures), desc=f"DocLayNet OCR [{split_name}]"):
                        rec, st, needs_cache_write = fut.result()
                        rec_id = int(rec["id"])
                        existing_records[rec_id] = rec
                        if needs_cache_write:
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cf.flush()
                        empty_sentinels += st["empty_sentinel"]
                        unicode_norm += st["unicode_norm"]
                        speckles += st["speckle_dropped"]

        ordered_records = [existing_records[idx] for idx in range(len(items))]
        cache_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n",
            encoding="utf-8",
        )
        empty_ocr_total = sum(1 for r in ordered_records if not r.get("words"))
        summary["splits"][split_name] = {
            "num_samples": len(ordered_records),
            "empty_sentinels_cleaned": empty_sentinels,
            "empty_ocr_total": empty_ocr_total,
            "unicode_words_normalized": unicode_norm,
            "speckle_boxes_removed": speckles,
        }

    meta_file = output_dir / "preprocess_meta.json"
    meta_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    default_output = REPO_ROOT / "datasets" / "doclaynet_100"
    parser = argparse.ArgumentParser(
        description="Sample 100 images/class from DocLayNet, split train/val/test, and run Tesseract OCR."
    )
    parser.add_argument("--source_dir", type=Path, default=Path(r"I:\My Drive\datasets\doclaynet"))
    parser.add_argument("--output_dir", type=Path, default=default_output)
    parser.add_argument("--samples_per_class", type=int, default=100)
    parser.add_argument("--train_ratio", type=float, default=0.5)
    parser.add_argument("--val_ratio", type=float, default=0.25)
    parser.add_argument("--test_ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--respect_original_split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample train/val/test from original DocLayNet splits to prevent document-level leakage.",
    )
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--tesseract_cmd", type=str, default=None)
    parser.add_argument("--lang", type=str, default="eng")
    parser.add_argument("--tesseract_config", type=str, default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    summary = prepare_doclaynet_subset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        samples_per_class=args.samples_per_class,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        respect_original_split=args.respect_original_split,
        image_size=args.image_size,
        num_workers=args.num_workers,
        tesseract_cmd=args.tesseract_cmd,
        lang=args.lang,
        tesseract_config=args.tesseract_config,
        force=args.force,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
