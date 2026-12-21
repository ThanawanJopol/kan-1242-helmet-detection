"""Audit an ERA image dataset for leakage between train, val and test.

Reads <data>/manifest.csv (columns: file, split, group, sha256) and the images. Writes to --out:

  duplicates.csv   every image in a duplicate group, with the reason
  audit.json       counts per split and per group, and the duplicate counts

Checks, across all splits:
  1. the same SHA-256 of the stored file;
  2. a 64-bit difference hash (dHash) at Hamming distance <= --dhash-max (near duplicates);
  3. one group (camera and day, or clip) in more than one split.

The exit code is 1 when any duplicate group or any group touches the test split from more
than one side. Fix that before you train: a test image that also sits in train is not a test.

Example:
  python -m era_ml.audit --data ~/datasets/helmet_v1 --out audit/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: compare each pixel with its right neighbour."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_pairs(hashes: list[int], max_dist: int) -> list[tuple[int, int, int]]:
    out = []
    for i in range(len(hashes) - 1):
        for j in range(i + 1, len(hashes)):
            d = bin(hashes[i] ^ hashes[j]).count("1")
            if d <= max_dist:
                out.append((i, j, d))
    return out


def group_pairs(n: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def run(data: Path, out: Path, dhash_max: int = 4) -> dict:
    rows = list(csv.DictReader((data / "manifest.csv").open()))
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        with Image.open(data / "images" / r["file"]) as im:
            r["dhash"] = f"{dhash(im):016x}"

    dup_rows, summary = [], {}
    by_sha: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_sha[r["sha256"]].append(i)
    sha_groups = [g for g in by_sha.values() if len(g) > 1]
    pairs = hamming_pairs([int(r["dhash"], 16) for r in rows], dhash_max)
    dh_groups = group_pairs(len(rows), [(a, b) for a, b, _ in pairs])
    for kind, groups in (("sha256", sha_groups), ("dhash", dh_groups)):
        cross = sum(1 for g in groups if len({rows[i]["split"] for i in g}) > 1)
        summary[kind] = {"groups": len(groups), "images_in_groups": sum(len(g) for g in groups),
                         "cross_split_groups": cross}
        for gi, g in enumerate(groups):
            for i in g:
                dup_rows.append({"check": kind, "group": f"{kind}-{gi}", "file": rows[i]["file"],
                                 "split": rows[i]["split"], "scene_group": rows[i]["group"]})
    scene_splits: dict[str, set] = defaultdict(set)
    for r in rows:
        scene_splits[r["group"]].add(r["split"])
    split_groups = {g: sorted(s) for g, s in scene_splits.items() if len(s) > 1}
    with (out / "duplicates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "group", "file", "split", "scene_group"])
        w.writeheader(); w.writerows(dup_rows)
    audit = {
        "images": len(rows),
        "per_split": {s: sum(1 for r in rows if r["split"] == s) for s in ("train", "val", "test")},
        "scene_groups": len(scene_splits),
        "scene_groups_in_more_than_one_split": len(split_groups),
        "duplicates": summary,
        "dhash_max": dhash_max,
    }
    audit["leak"] = bool(split_groups or summary["sha256"]["cross_split_groups"] or summary["dhash"]["cross_split_groups"])
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dhash-max", type=int, default=4)
    args = ap.parse_args()
    audit = run(args.data, args.out, args.dhash_max)
    print(json.dumps(audit, indent=2))
    sys.exit(1 if audit["leak"] else 0)


if __name__ == "__main__":
    main()
