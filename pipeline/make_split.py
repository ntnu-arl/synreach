#!/usr/bin/env python3
"""
pipeline/make_split.py  –  Create a train/val/test split for the affordance dataset.

Split is done at the object level (all robot entries for an object go to the
same partition), stratified by object_class so class ratios are preserved.

Creates dataset/train/, dataset/val/ and dataset/test/ folders, each containing:
  - pt_files/   (symlinks to the original .pt files)
  - metadata.csv

Usage:
    python pipeline/make_split.py --split 70 15 15     # 70% train / 15% val / 15% test
    python pipeline/make_split.py --split 80 10 10
    python pipeline/make_split.py --split 70 15 15 --seed 99
    python pipeline/make_split.py --split 70 15 15 --dataset_dir dataset
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def make_split(train_pct: float, val_pct: float, test_pct: float, seed: int, dataset_dir: Path) -> None:
    src_pt_dir  = dataset_dir / "pt_files"
    csv_path    = dataset_dir / "metadata.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at {csv_path}")

    df = pd.read_csv(csv_path)

    # one row per unique object (ignore robot dimension for the split)
    objects = df[["object_name", "object_class"]].drop_duplicates("object_name")

    rng      = np.random.default_rng(seed)
    val_objs  = set()
    test_objs = set()

    # stratified by class: pick ~val_pct / ~test_pct % of objects from each
    # class for val/test, the rest goes to train
    for cls, grp in objects.groupby("object_class"):
        # sorted() before permuting: metadata.csv row order isn't guaranteed
        # identical across dataset dirs (parallel/claims-based generation
        # order varies run to run), and rng.permutation(names) depends on
        # input order for a fixed seed. Sorting first makes the split depend
        # only on the (seed, object set) pair, so the SAME seed run against
        # dataset_merged and dataset_merged -- which share the
        # same underlying objects -- puts each object in the same split in
        # both, and no object is trained-on in one and tested-on in the other.
        names = sorted(grp["object_name"].tolist())
        n     = len(names)
        perm  = rng.permutation(names)

        n_val  = round(n * val_pct / 100)
        n_test = round(n * test_pct / 100)
        if val_pct > 0:
            n_val = max(1, n_val)
        if test_pct > 0:
            n_test = max(1, n_test)

        # shrink val/test if they'd eat the whole class, leaving nothing for train
        while n_val + n_test > n:
            if n_test > 0 and n_test >= n_val:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break

        val_objs.update(perm[:n_val].tolist())
        test_objs.update(perm[n_val:n_val + n_test].tolist())

    is_val   = df["object_name"].isin(val_objs)
    is_test  = df["object_name"].isin(test_objs)
    is_train = ~is_val & ~is_test

    df_train = df[is_train].reset_index(drop=True)
    df_val   = df[is_val].reset_index(drop=True)
    df_test  = df[is_test].reset_index(drop=True)

    for split_name, split_df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        split_dir    = dataset_dir / split_name
        split_pt_dir = split_dir / "pt_files"
        split_pt_dir.mkdir(parents=True, exist_ok=True)

        # Wipe every existing symlink first, so files that dropped out of
        # metadata.csv (e.g. a deleted object) don't
        # linger as stale links from a previous split. The split dir is rebuilt
        # to reference EXACTLY the rows in split_df — nothing more.
        for old in split_pt_dir.iterdir():
            if old.is_symlink() or old.is_file():
                old.unlink()

        # one .pt = one (object, robot), so file_name is unique per row; the
        # .unique() is belt-and-braces against a stale metadata.csv.
        for fname in split_df["file_name"].unique():
            src = src_pt_dir / fname
            if not src.exists():
                raise FileNotFoundError(
                    f"metadata.csv references {fname} but {src} is missing — "
                    "reconcile the dataset before splitting")
            (split_pt_dir / fname).symlink_to(src.resolve())

        split_df.to_csv(split_dir / "metadata.csv", index=False)

    total_objs  = len(objects)
    n_val_obj   = len(val_objs)
    n_test_obj  = len(test_objs)
    n_train_obj = total_objs - n_val_obj - n_test_obj

    print(f"Split: {train_pct:.0f}% train / {val_pct:.0f}% val / {test_pct:.0f}% test  (seed={seed})")
    print(f"  Objects : {n_train_obj} train / {n_val_obj} val / {n_test_obj} test  ({total_objs} total)")
    print(f"  Rows    : {len(df_train)} train / {len(df_val)} val / {len(df_test)} test  ({len(df)} total)")
    print(f"  Written : {dataset_dir}/train/")
    print(f"            {dataset_dir}/val/")
    print(f"            {dataset_dir}/test/")

    # per-class breakdown
    split_col = np.where(is_val, "val", np.where(is_test, "test", "train"))
    breakdown = (
        df.assign(split=split_col)
          .groupby(["object_class", "split"])
          .agg(rows=("file_id", "count"))
          .unstack(fill_value=0)
    )
    breakdown.columns = breakdown.columns.droplevel(0)
    print()
    print(breakdown.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create train/val/test split for affordance dataset")
    parser.add_argument("--split", type=int, nargs=3, required=True,
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="Percentages for train/val/test, must sum to 100 (e.g. 70 15 15)")
    parser.add_argument("--seed",  type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--dataset_dir", default=str(cfg["dataset_dir"]),
                        help="Dataset root (default: project_config.json's dataset_dir)")
    args = parser.parse_args()

    train_pct, val_pct, test_pct = args.split

    if any(p < 0 for p in args.split):
        parser.error("--split percentages must be non-negative")
    if sum(args.split) != 100:
        parser.error(f"--split percentages must sum to 100 (got {sum(args.split)})")
    if train_pct <= 0:
        parser.error("--split TRAIN percentage must be > 0")

    make_split(train_pct, val_pct, test_pct, args.seed, Path(args.dataset_dir))
