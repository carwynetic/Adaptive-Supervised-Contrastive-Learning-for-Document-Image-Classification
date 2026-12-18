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


DOC_CATEGORIES = {
    "Financial Reports",
    "Manuals",
    "Scientific Articles",
    "Laws and Regulations",
    "Patents",
    "Government Tenders",
}


def _save_doclaynet_sample(args: Tuple[int, str, Any, str, Path]) -> Dict[str, str]:
    idx, split_name, image, doc_category, out_dir = args
    safe_label = doc_category.replace("/", "_").replace(" ", "_")
    class_dir = out_dir / safe_label
    class_dir.mkdir(parents=True, exist_ok=True)

    img_path = class_dir / f"{split_name}_{idx:06d}.png"
    if not img_path.exists():
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(img_path, format="PNG", optimize=False)

    return {
        "image_path": str(img_path.relative_to(out_dir)).replace("\\", "/"),
        "doc_category": doc_category,
        "folder": safe_label,
        "original_split": split_name,
    }


def download_doclaynet(
    output_dir: Path,
    num_workers: int,
    dataset_name: str = "docling-project/DocLayNet",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {dataset_name} from Hugging Face (document-level labels only)...")
    ds_dict = load_dataset(dataset_name)

    records = []
    for split_name, split_ds in ds_dict.items():
        cat_feat = split_ds.features.get("doc_category")
        cols_to_keep = [c for c in ("image", "doc_category") if c in split_ds.column_names]
        split_ds = split_ds.select_columns(cols_to_keep)

        tasks = []
        for idx, row in enumerate(split_ds):
            raw_cat = row["doc_category"]
            if cat_feat is not None and hasattr(cat_feat, "int2str"):
                doc_category = cat_feat.int2str(raw_cat)
            else:
                doc_category = str(raw_cat)
            tasks.append((idx, split_name, row["image"], doc_category, output_dir))

        print(f"[{split_name}] Saving {len(tasks)} images with {num_workers} threads...")
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_save_doclaynet_sample, t) for t in tasks]
            iterator = as_completed(futures)
            if tqdm is not None:
                iterator = tqdm(iterator, total=len(futures), desc=f"DocLayNet-{split_name}")
            for fut in iterator:
                records.append(fut.result())

    meta_path = output_dir / "labels.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in sorted(records, key=lambda r: r["image_path"]):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done! Saved {len(records)} images and document-level labels to {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DocLayNet images with doc_category labels.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("datasets/doclaynet"),
        help="Output directory for images and labels.jsonl",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(32, (os.cpu_count() or 4) * 2),
        help="Number of worker threads for saving images.",
    )
    args = parser.parse_args()
    download_doclaynet(args.output_dir, args.num_workers)


if __name__ == "__main__":
    main()
