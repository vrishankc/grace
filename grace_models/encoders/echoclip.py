"""Frozen EchoCLIP image embeddings for MIMIC-IV-ECHO DICOMs (Christensen et al., Nat Med 2024).

    pip install open_clip_torch pydicom pylibjpeg pylibjpeg-libjpeg        # see o2/setup_env.sh
    python -m grace_models.encoders.echoclip --manifest derived/features/echo_manifest_24h_lb8760_ed.csv
    # SLURM array (O2): each task embeds every num_shards-th DICOM and writes its own file
    python -m grace_models.encoders.echoclip --manifest ... --shard-index $SLURM_ARRAY_TASK_ID --num-shards 8

Per DICOM: sample up to `frames` evenly spaced frames -> EchoCLIP image encoder -> L2-normalized frame
embeddings -> mean -> one vector. Output: derived/features/echoclip/part_<shard>.parquet
(dicom_filepath, e0..e511). Resumable: DICOMs already in ANY part file are skipped, so rerunning the same
command (or the whole array) continues where it stopped.

Preprocessing follows the EchoCLIP README (frames -> PIL -> the model's `preprocess_val`, 224x224).
TODO before reporting: check github.com/echonet/echo_CLIP for sector cropping/masking and frame stride;
we use the plain transform.
EchoCLIP's weights come from the Hugging Face hub (download once on a login node; compute nodes may
have no internet, then pass --offline). NO MIMIC data is sent anywhere.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import sources
from ..features.echo import EMB_DIR, load_dicom_embeddings, normalize_relpath

HF_ID = "hf-hub:mkaichristensen/echo-clip"


def read_dicom_frames(path: Path, n_frames: int) -> np.ndarray:
    """-> uint8 array (T, H, W, 3) RGB."""
    import pydicom
    try:
        from pydicom.pixels import convert_color_space          # pydicom >= 3
    except ImportError:
        from pydicom.pixel_data_handlers.util import convert_color_space

    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array
    spp = int(getattr(ds, "SamplesPerPixel", 1))
    if arr.ndim == 2:                       # single grayscale frame
        arr = arr[None]
    elif arr.ndim == 3 and spp == 3:        # single colour frame (H, W, 3)
        arr = arr[None]
    if arr.ndim == 3:                       # (T, H, W) grayscale clip
        arr = np.repeat(arr[..., None], 3, axis=-1)
    pi = str(getattr(ds, "PhotometricInterpretation", "RGB"))
    if pi.startswith("YBR"):                # MIMIC-IV-ECHO DICOMs are YBR_FULL_422
        arr = convert_color_space(arr, pi, "RGB", per_frame=True)
    idx = np.linspace(0, len(arr) - 1, num=min(n_frames, len(arr))).round().astype(int)
    return arr[idx].astype(np.uint8)


def pick_device(pref: str):
    import torch
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dicom_root(arg: str | None) -> Path:
    """Folder that dicom_filepath is relative to (the dataset version folder, e.g. .../mimic-iv-echo/1.0.1)."""
    if arg:
        return Path(arg)
    rec = sources()["echo_records"]
    if rec is None:
        raise FileNotFoundError("echo-record-list.csv not found; pass --dicom-root or set GRACE_DATASETS")
    return rec.parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="CSV from `train echo-manifest` (needs dicom_filepath)")
    ap.add_argument("--dicom-root", default=None, help="default: folder of echo-record-list.csv")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--batch-dicoms", type=int, default=8, help="DICOMs per forward pass")
    ap.add_argument("--shard-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N DICOMs of this shard")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--offline", action="store_true", help="HF_HUB_OFFLINE=1 (weights already cached)")
    args = ap.parse_args(argv)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import open_clip
    import torch
    from PIL import Image

    device = pick_device(args.device)
    model, _, preprocess = open_clip.create_model_and_transforms(HF_ID, device=device)
    model.eval()

    root = dicom_root(args.dicom_root)
    todo = normalize_relpath(pd.read_csv(args.manifest, usecols=["dicom_filepath"]).dicom_filepath)
    todo = pd.Series(sorted(todo.unique()))
    todo = todo[np.arange(len(todo)) % args.num_shards == args.shard_index]
    try:
        done = set(load_dicom_embeddings().dicom_filepath)
    except FileNotFoundError:
        done = set()
    todo = todo[~todo.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EMB_DIR / f"part_{args.shard_index:03d}.parquet"
    print(f"shard {args.shard_index}/{args.num_shards}: {len(todo):,} DICOMs to embed on {device} -> {out_path}",
          flush=True)

    existing = pd.read_parquet(out_path) if out_path.exists() else None
    rows, missing, failed, t0 = [], 0, 0, time.time()

    def save():
        nonlocal existing, rows
        if not rows:
            return
        new = pd.DataFrame(rows)
        existing = new if existing is None else pd.concat([existing, new], ignore_index=True)
        tmp = out_path.with_suffix(".tmp.parquet")
        existing.to_parquet(tmp, index=False)
        tmp.replace(out_path)                 # atomic: a killed job never leaves a half-written file
        rows = []

    batch_x, batch_n, batch_rel = [], [], []

    def flush_batch():
        nonlocal batch_x, batch_n, batch_rel
        if not batch_x:
            return
        x = torch.cat(batch_x).to(device)
        with torch.no_grad():
            z = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
        for rel, chunk in zip(batch_rel, torch.split(z, batch_n)):
            v = chunk.mean(0).cpu().numpy()
            rows.append({"dicom_filepath": rel, **{f"e{j}": float(x_) for j, x_ in enumerate(v)}})
        batch_x, batch_n, batch_rel = [], [], []

    for i, rel in enumerate(todo, 1):
        path = root / rel
        if not path.exists():
            missing += 1
        else:
            try:
                frames = read_dicom_frames(path, args.frames)
                batch_x.append(torch.stack([preprocess(Image.fromarray(f)) for f in frames]))
                batch_n.append(len(frames))
                batch_rel.append(rel)
            except Exception as e:  # compressed transfer syntax without a decoder, corrupt file, ...
                failed += 1
                print(f"  skip {rel}: {type(e).__name__}: {e}", flush=True)
        if len(batch_x) >= args.batch_dicoms:
            flush_batch()
        if i % args.save_every == 0:
            flush_batch()
            save()
            rate = i / (time.time() - t0)
            print(f"  {i:,}/{len(todo):,}  {rate:.1f} DICOM/s  missing {missing:,}  failed {failed:,}", flush=True)
    flush_batch()
    save()
    print(f"done: {len(todo) - missing - failed:,} embedded, {missing:,} not on disk, {failed:,} unreadable")


if __name__ == "__main__":
    main()
