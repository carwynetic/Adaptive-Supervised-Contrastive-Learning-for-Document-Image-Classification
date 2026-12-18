from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import zipfile

import requests
from tqdm import tqdm

DOCLAYNET_CORE_URL = (
    "https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/"
    "dax-doclaynet/1.0.0/DocLayNet_core.zip"
)

_thread_local = threading.local()
_handle_lock = threading.Lock()
_open_sessions: List[requests.Session] = []
_open_zipfiles: List[zipfile.ZipFile] = []


def _get_http_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
        with _handle_lock:
            _open_sessions.append(session)
    return session


def _get_zip_handle(zip_path: Path) -> zipfile.ZipFile:
    zf = getattr(_thread_local, "zf", None)
    if zf is None or zf.fp is None:
        zf = zipfile.ZipFile(zip_path, "r")
        _thread_local.zf = zf
        with _handle_lock:
            _open_zipfiles.append(zf)
    return zf


def _close_thread_handles() -> None:
    with _handle_lock:
        for s in _open_sessions:
            try:
                s.close()
            except Exception:
                pass
        _open_sessions.clear()
        for zf in _open_zipfiles:
            try:
                zf.close()
            except Exception:
                pass
        _open_zipfiles.clear()


def _set_windows_sparse(path: Path) -> None:
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["fsutil", "sparse", "setflag", str(path)],
                capture_output=True,
                check=False,
            )
        except OSError:
            pass


def _probe_remote(url: str) -> Tuple[int, str, bool]:
    resp = requests.head(url, allow_redirects=True, timeout=30)
    resp.raise_for_status()
    total_size = int(resp.headers["Content-Length"])
    etag = resp.headers.get("ETag", "").strip('"')
    accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
    return total_size, etag, accept_ranges


def _download_chunk(
    url: str,
    chunk_idx: int,
    start: int,
    end: int,
    part_fh: Any,
    done_fh: Any,
    write_lock: threading.Lock,
    max_retries: int = 6,
) -> int:
    expected_len = end - start + 1
    headers = {"Range": f"bytes={start}-{end}"}
    session = _get_http_session()

    for attempt in range(max_retries):
        try:
            with session.get(url, headers=headers, timeout=(15, 120), stream=True) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP {resp.status_code} for chunk {chunk_idx}")
                buf = bytearray()
                for block in resp.iter_content(chunk_size=1024 * 1024):
                    if block:
                        buf.extend(block)
                if len(buf) != expected_len:
                    raise RuntimeError(
                        f"Chunk {chunk_idx} size mismatch: got {len(buf)}, expected {expected_len}"
                    )
            with write_lock:
                part_fh.seek(start)
                part_fh.write(buf)
                done_fh.write(f"{chunk_idx}\n")
                done_fh.flush()
            return expected_len
        except Exception:
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(30.0, 1.5 * (2**attempt)))
    return 0


def download_zip_multithreaded(
    url: str,
    zip_path: Path,
    num_workers: int,
    chunk_size_mb: int = 16,
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    total_size, etag, accept_ranges = _probe_remote(url)

    if zip_path.exists() and zip_path.stat().st_size == total_size:
        print(f"Found complete archive: {zip_path} ({total_size / 1024**3:.2f} GiB)")
        return

    if not accept_ranges:
        raise RuntimeError("Remote server does not support HTTP Range requests.")

    part_path = Path(f"{zip_path}.part")
    meta_path = Path(f"{zip_path}.meta.json")
    done_path = Path(f"{zip_path}.done")

    chunk_size = chunk_size_mb * 1024 * 1024
    num_chunks = (total_size + chunk_size - 1) // chunk_size

    completed: Set[int] = set()
    reuse_existing = False
    if part_path.exists() and meta_path.exists() and done_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("total_size") == total_size
                and meta.get("chunk_size") == chunk_size
                and (not etag or meta.get("etag") == etag)
                and part_path.stat().st_size == total_size
            ):
                reuse_existing = True
                for line in done_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.isdigit():
                        completed.add(int(line))
        except Exception:
            reuse_existing = False
            completed.clear()

    if not reuse_existing:
        with part_path.open("wb") as f:
            pass
        _set_windows_sparse(part_path)
        with part_path.open("r+b") as f:
            f.truncate(total_size)
        meta_path.write_text(
            json.dumps(
                {
                    "url": url,
                    "etag": etag,
                    "total_size": total_size,
                    "chunk_size": chunk_size,
                    "num_chunks": num_chunks,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        done_path.write_text("", encoding="utf-8")

    pending = [idx for idx in range(num_chunks) if idx not in completed]
    already_bytes = sum(
        min(chunk_size, total_size - idx * chunk_size) for idx in completed
    )
    print(
        f"Downloading {zip_path.name} ({total_size / 1024**3:.2f} GiB) | "
        f"{len(pending)}/{num_chunks} chunks remaining | {num_workers} threads..."
    )

    write_lock = threading.Lock()
    try:
        with (
            part_path.open("r+b") as part_fh,
            done_path.open("a", encoding="utf-8") as done_fh,
            tqdm(
                total=total_size,
                initial=already_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="DocLayNet_core.zip",
            ) as pbar,
            ThreadPoolExecutor(max_workers=num_workers) as executor,
        ):
            futures = []
            for idx in pending:
                start = idx * chunk_size
                end = min(total_size - 1, start + chunk_size - 1)
                futures.append(
                    executor.submit(
                        _download_chunk,
                        url,
                        idx,
                        start,
                        end,
                        part_fh,
                        done_fh,
                        write_lock,
                    )
                )
            for fut in as_completed(futures):
                written = fut.result()
                pbar.update(written)
    finally:
        _close_thread_handles()

    if zip_path.exists():
        zip_path.unlink()
    part_path.rename(zip_path)
    meta_path.unlink(missing_ok=True)
    done_path.unlink(missing_ok=True)
    print(f"Download finished: {zip_path}")


def _extract_one(
    args: Tuple[Path, str, str, str, str, str, int, str, Path]
) -> Dict[str, Any]:
    (
        zip_path,
        member_name,
        split_name,
        doc_category,
        safe_label,
        doc_name,
        page_no,
        collection,
        out_dir,
    ) = args
    file_basename = Path(member_name).name
    out_path = out_dir / safe_label / f"{split_name}_{file_basename}"

    if not out_path.exists() or out_path.stat().st_size == 0:
        zf = _get_zip_handle(zip_path)
        data = zf.read(member_name)
        out_path.write_bytes(data)

    return {
        "image_path": str(out_path.relative_to(out_dir)).replace("\\", "/"),
        "doc_category": doc_category,
        "folder": safe_label,
        "original_split": split_name,
        "doc_name": doc_name,
        "page_no": page_no,
        "collection": collection,
    }


def extract_doclaynet_by_category(
    zip_path: Path,
    output_dir: Path,
    num_workers: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Inspecting archive index: {zip_path}...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        name_set = set(names)

        split_jsons: Dict[str, str] = {}
        for split_name in ("train", "val", "test"):
            suffix = f"COCO/{split_name}.json"
            matches = [n for n in names if n == suffix or n.endswith("/" + suffix)]
            if not matches:
                raise FileNotFoundError(f"Could not find {suffix} inside {zip_path}")
            split_jsons[split_name] = matches[0]

        tasks: List[Tuple[Path, str, str, str, str, str, int, str, Path]] = []
        categories: Set[str] = set()
        class_counts: Dict[str, int] = {}

        for split_name, json_member in split_jsons.items():
            prefix = json_member[: -len(f"COCO/{split_name}.json")]
            print(f"Reading {json_member}...")
            with zf.open(json_member) as f:
                coco = json.load(f)
            for info in coco["images"]:
                file_name = info["file_name"]
                doc_category = str(info["doc_category"])
                safe_label = doc_category.replace("/", "_").replace(" ", "_")
                categories.add(safe_label)
                class_counts[doc_category] = class_counts.get(doc_category, 0) + 1

                cand1 = f"{prefix}PNG/{file_name}"
                cand2 = f"{prefix}{file_name}"
                if cand1 in name_set:
                    member_name = cand1
                elif cand2 in name_set:
                    member_name = cand2
                else:
                    raise FileNotFoundError(f"Image {file_name} not found in {zip_path}")

                tasks.append(
                    (
                        zip_path,
                        member_name,
                        split_name,
                        doc_category,
                        safe_label,
                        str(info.get("doc_name", "")),
                        int(info.get("page_no", -1)),
                        str(info.get("collection", "")),
                        output_dir,
                    )
                )

    for safe_label in sorted(categories):
        (output_dir / safe_label).mkdir(parents=True, exist_ok=True)

    print("Class distribution across all splits:")
    for cat, cnt in sorted(class_counts.items()):
        print(f"  - {cat}: {cnt}")

    print(f"Extracting {len(tasks)} PNG images with {num_workers} threads to {output_dir}...")
    records: List[Dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_extract_one, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting PNGs"):
                records.append(fut.result())
    finally:
        _close_thread_handles()

    meta_path = output_dir / "labels.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for rec in sorted(records, key=lambda r: r["image_path"]):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done! Extracted {len(records)} images and wrote labels to {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download official DocLayNet_core.zip (IBM) and extract images by doc_category."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("datasets/doclaynet"),
        help="Output directory for class folders and labels.jsonl",
    )
    parser.add_argument(
        "--zip_path",
        type=Path,
        default=Path("datasets/DocLayNet_core.zip"),
        help="Local path to save/read DocLayNet_core.zip",
    )
    parser.add_argument(
        "--download_workers",
        type=int,
        default=12,
        help="Number of concurrent HTTP Range threads for downloading the zip.",
    )
    parser.add_argument(
        "--extract_workers",
        type=int,
        default=min(32, (os.cpu_count() or 4) * 2),
        help="Number of worker threads for extracting PNGs from the zip.",
    )
    parser.add_argument(
        "--chunk_size_mb",
        type=int,
        default=16,
        help="Chunk size in MiB per HTTP Range request.",
    )
    parser.add_argument(
        "--remove_zip",
        action="store_true",
        help="Delete DocLayNet_core.zip after extraction completes.",
    )
    args = parser.parse_args()

    download_zip_multithreaded(
        url=DOCLAYNET_CORE_URL,
        zip_path=args.zip_path,
        num_workers=args.download_workers,
        chunk_size_mb=args.chunk_size_mb,
    )
    extract_doclaynet_by_category(
        zip_path=args.zip_path,
        output_dir=args.output_dir,
        num_workers=args.extract_workers,
    )
    if args.remove_zip and args.zip_path.exists():
        args.zip_path.unlink()
        print(f"Removed archive: {args.zip_path}")


if __name__ == "__main__":
    main()
