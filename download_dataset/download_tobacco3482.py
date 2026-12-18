from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

from datasets import load_dataset
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _save_sample(args: Tuple[int, Any, str, Path]) -> Tuple[str, str, str]:
    idx, image, label_name, out_dir = args
    safe_label = label_name.replace("/", "_").replace(" ", "_")
    class_dir = out_dir / safe_label
    class_dir.mkdir(parents=True, exist_ok=True)

    img_path = class_dir / f"{idx:05d}.png"
    if not img_path.exists():
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(img_path, format="PNG", optimize=False)

    return str(img_path.relative_to(out_dir)), label_name, safe_label


def download_tobacco3482(
    output_dir: Path,
    num_workers: int,
    dataset_name: str = "maveriq/tobacco3482",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {dataset_name} from Hugging Face...")
    ds_dict = load_dataset(dataset_name)

    tasks = []
    global_idx = 0
    for split_name, split_ds in ds_dict.items():
        label_feat = split_ds.features.get("label")
        for row in split_ds:
            raw_label = row["label"]
            if label_feat is not None and hasattr(label_feat, "int2str"):
                label_name = label_feat.int2str(raw_label)
            else:
                label_name = str(raw_label)
            tasks.append((global_idx, row["image"], label_name, output_dir))
            global_idx += 1

    print(f"Saving {len(tasks)} images with {num_workers} threads to {output_dir}...")
    records = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_save_sample, t) for t in tasks]
        iterator = as_completed(futures)
        if tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc="Tobacco-3482")
        for fut in iterator:
            rel_path, label_name, safe_label = fut.result()
            records.append({
                "image_path": rel_path.replace("\\", "/"),
                "label": label_name,
                "folder": safe_label,
            })

    meta_path = output_dir / "labels.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in sorted(records, key=lambda r: r["image_path"]):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done! Saved {len(records)} images and metadata to {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Tobacco-3482 images and labels.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("datasets/tobacco3482"),
        help="Output directory for images and labels.jsonl",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(32, (os.cpu_count() or 4) * 2),
        help="Number of worker threads for saving images.",
    )
    args = parser.parse_args()
    download_tobacco3482(args.output_dir, args.num_workers)


if __name__ == "__main__":
    main()
