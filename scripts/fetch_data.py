#!/usr/bin/env python
"""Download real sequences into ``data/`` in the layout ``monogeo.realdata`` reads.

    python scripts/fetch_data.py --dataset kitti_raw                 # every drive in the config
    python scripts/fetch_data.py --dataset kitti_raw --drives 2011_09_26_drive_0002
    python scripts/fetch_data.py --dataset euroc                     # Vicon Room 1, 6 GB

KITTI (CC BY-NC-SA 3.0): https://www.cvlibs.net/datasets/kitti/raw_data.php
EuRoC MAV: https://doi.org/10.3929/ethz-b-000690084
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from monogeo.cli import cfg_get, load_config

KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
EUROC = (
    "https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
    "02ecda9a-298f-498b-970c-b7c44334d880/content"
)


def download(url: str, dest: Path) -> Path:
    """Fetch ``url`` with curl, resuming a partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fsSL", "--retry", "5", "-C", "-", "-o", str(dest), url]
    subprocess.run(cmd, check=True)
    return dest


def extract(archive: Path, root: Path, wanted: tuple[str, ...]) -> None:
    """Unpack only the members whose path contains one of ``wanted``."""
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root, [n for n in zf.namelist() if any(w in n for w in wanted)])


def fetch_drive(drive: str, root: Path) -> None:
    day = drive.split("_drive_")[0]
    if (root / day / f"{drive}_sync").is_dir():
        return
    archive = download(f"{KITTI}/{drive}/{drive}_sync.zip", root / f"{drive}_sync.zip")
    extract(archive, root, ("/image_02/", "/velodyne_points/", "/oxts/"))
    archive.unlink()
    print(f"[fetch_data] {drive}", flush=True)


def fetch_euroc(root: Path) -> None:
    archive = download(EUROC, root / "vicon_room1.zip")
    with zipfile.ZipFile(archive) as outer:
        for name in outer.namelist():
            if name.endswith(".zip") and "/._" not in name:  # one ASL archive per sequence
                inner = Path(outer.extract(name, root / "archives"))
                extract(inner, root / inner.stem, ("mav0/cam0", "mav0/state", "mav0/pointcloud"))
                inner.unlink()
                print(f"[fetch_data] {inner.stem}", flush=True)
    archive.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["kitti_raw", "euroc"], required=True)
    ap.add_argument("--drives", nargs="*", help="KITTI drives; default: all in --config")
    ap.add_argument("--config", default="configs/kitti.yaml")
    ap.add_argument("--root", default="data")
    args = ap.parse_args()
    root = Path(args.root) / args.dataset

    if args.dataset == "euroc":
        fetch_euroc(root)
        return
    drives = args.drives
    if not drives:
        cfg = load_config(args.config)
        names = cfg_get(cfg, "data.train_sequences") + cfg_get(cfg, "data.test_sequences")
        names.append(cfg_get(cfg, "data.eval_sequence"))
        drives = [n.partition(":")[2] for n in names]
    for day in sorted({d.split("_drive_")[0] for d in drives}):
        archive = download(f"{KITTI}/{day}_calib.zip", root / f"{day}_calib.zip")
        extract(archive, root, ("calib",))
        archive.unlink()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda d: fetch_drive(d, root), drives))


if __name__ == "__main__":
    main()
