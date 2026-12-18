from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

from datasets import Image as HFImage, load_dataset
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _load_pil_image(image_data: Any) -> Image.Image:
    if isinstance(image_data, Image.Image):
        return image_data
    if isinstance(image_data, dict):
        raw_bytes = image_data.get("bytes")
        if raw_bytes is not None:
            return Image.open(io.BytesIO(raw_bytes))
        raw_path = image_data.get("path")
        if raw_path:
            return Image.open(raw_path)
    return Image.open(image_data)


def _save_sample(args: Tuple[int, Any, str, Path]) -> Tuple[str, str, str]:
    idx, image_data, label_name, out_dir = args
    safe_label = label_name.replace("/", "_").replace(" ", "_")
    class_dir = out_dir / safe_label
    class_dir.mkdir(parents=True, exist_ok=True)

    img_path = class_dir / f"{idx:05d}.png"
    if not img_path.exists():
        with _load_pil_image(image_data) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(img_path, format="PNG", optimize=False)

    return str(img_path.relative_to(out_dir)), label_name, safe_label


def download_tobacco3482(
    output_dir: Path,
    num_workers: int,
    dataset_name: str = "maveriq/tobacco3482",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {dataset_name} from Hugging Face...")
    ds_dict = load_dataset(dataset_name)

    total_samples = sum(len(split_ds) for split_ds in ds_dict.values())
    max_in_flight = max(1, num_workers * 2)
    print(f"Saving {total_samples} images with {num_workers} threads to {output_dir}...")

    records = []
    pending = set()
    global_idx = 0
    pbar = tqdm(total=total_samples, desc="Tobacco-3482") if tqdm is not None else None

    def _collect_done(done_futures: Any) -> None:
        for fut in done_futures:
            rel_path, lbl, safe_lbl = fut.result()
            records.append({
                "image_path": rel_path.replace("\\", "/"),
                "label": lbl,
                "folder": safe_lbl,
            })
            if pbar is not None:
                pbar.update(1)

    try:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            for split_ds in ds_dict.values():
                label_feat = split_ds.features.get("label")
                split_ds = split_ds.cast_column("image", HFImage(decode=False))
                for row in split_ds:
                    raw_label = row["label"]
                    if label_feat is not None and hasattr(label_feat, "int2str"):
                        label_name = label_feat.int2str(raw_label)
                    else:
                        label_name = str(raw_label)

                    pending.add(executor.submit(_save_sample, (global_idx, row["image"], label_name, output_dir)))
                    global_idx += 1

                    if len(pending) >= max_in_flight:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        _collect_done(done)

            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                _collect_done(done)
    finally:
        if pbar is not None:
            pbar.close()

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
