"""KITTI and EuRoC loaders.

Every loader returns world->camera poses and depth in the frame of the camera
that took the images. Lidar and laser-scan depth is sparse: zero means unknown.
"""

from __future__ import annotations

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

EARTH_RADIUS_M = 6378137.0


def resize_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Intrinsics after an image resize, with pixel centres at integer coordinates."""
    out = np.asarray(K, np.float64).copy()
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] = (out[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (out[1, 2] + 0.5) * sy - 0.5
    return out


def project_depth(
    points: np.ndarray, T_cam: np.ndarray, K: np.ndarray, size: tuple[int, int]
) -> np.ndarray:
    """Depth image of a point cloud; the nearest point wins each pixel, 0 is empty."""
    cam = points[:, :3] @ T_cam[:3, :3].T + T_cam[:3, 3]
    cam = cam[cam[:, 2] > 0.1]
    uv = np.rint((cam[:, :2] / cam[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    ok = (uv >= 0).all(1) & (uv[:, 0] < size[1]) & (uv[:, 1] < size[0])
    uv, z = uv[ok], cam[ok, 2]
    order = np.argsort(-z)
    depth = np.zeros(size, np.float32)
    depth[uv[order, 1], uv[order, 0]] = z[order]
    return depth


def drop_hidden_points(depth: np.ndarray, radius: int = 4, tolerance: float = 0.1) -> np.ndarray:
    """Remove points seen through gaps in a nearer surface of a sparse depth image."""
    far = np.where(depth > 0, depth, np.inf).astype(np.float32)
    nearest = cv2.erode(far, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    return np.where(depth / (1.0 + tolerance) <= nearest, depth, 0.0).astype(np.float32)


def _read_calib(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(":")
        try:
            out[key.strip()] = np.array([float(v) for v in value.split()])
        except ValueError:  # the calib_time line
            continue
    return out


def _rigid(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R).reshape(3, 3)
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def _camera_from_projection(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split ``P = K [I | t]`` into ``K`` and the camera-0 -> camera-n transform."""
    P = P.reshape(3, 4)
    K = P[:, :3]
    return K, _rigid(np.eye(3), np.linalg.inv(K) @ P[:, 3])


def _load_images(paths: list[Path], size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    frames, native = [], (0, 0)
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"unreadable image {p}")
        native = img.shape[:2]
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.stack(frames), native


def _pick(paths: list[Path], start: int, num_frames: int, where: Path) -> list[Path]:
    paths = paths[start : start + num_frames]
    if not paths:
        raise FileNotFoundError(f"no images in {where}")
    return paths


def _oxts_pose(values: np.ndarray, scale: float) -> np.ndarray:
    """IMU -> world transform of one GPS/IMU record (Mercator projection, KITTI devkit)."""
    lat, lon, alt, roll, pitch, yaw = values[:6]
    t = [
        scale * np.radians(lon) * EARTH_RADIUS_M,
        scale * EARTH_RADIUS_M * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)),
        alt,
    ]
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return _rigid(Rz @ Ry @ Rx, t)


def kitti_raw(
    root: Path, drive: str, size: tuple[int, int], num_frames: int, start: int = 0
) -> dict[str, object]:
    """A synced KITTI raw drive, e.g. ``2011_09_26_drive_0002``: colour camera, lidar, GPS/IMU."""
    match = re.fullmatch(r"(\d{4}_\d{2}_\d{2})_drive_\d{4}", drive)
    if not match:
        raise ValueError(f"expected a drive such as 2011_09_26_drive_0002, got {drive!r}")
    day = Path(root) / "kitti_raw" / match[1]
    base = day / f"{drive}_sync"
    img_dir = base / "image_02" / "data"
    if not img_dir.is_dir():
        raise FileNotFoundError(
            f"KITTI raw drive not found at {base}; run "
            f"`python scripts/fetch_data.py --dataset kitti_raw --drives {drive}`"
        )
    paths = _pick(sorted(img_dir.glob("*.png")), start, num_frames, img_dir)
    frames, native = _load_images(paths, size)

    cam = _read_calib(day / "calib_cam_to_cam.txt")
    velo = _read_calib(day / "calib_velo_to_cam.txt")
    imu = _read_calib(day / "calib_imu_to_velo.txt")
    K, T_cam2_cam0 = _camera_from_projection(cam["P_rect_02"])
    T_cam2_velo = T_cam2_cam0 @ _rigid(cam["R_rect_00"], np.zeros(3)) @ _rigid(velo["R"], velo["T"])
    T_cam2_imu = T_cam2_velo @ _rigid(imu["R"], imu["T"])
    K = resize_intrinsics(K, size[1] / native[1], size[0] / native[0])

    oxts_dir = base / "oxts" / "data"
    first = np.loadtxt(sorted(oxts_dir.glob("*.txt"))[0])
    scale = np.cos(np.radians(first[0]))
    T_origin = np.linalg.inv(_oxts_pose(first, scale))
    poses, depths = [], []
    for p in paths:
        T_world_imu = T_origin @ _oxts_pose(np.loadtxt(oxts_dir / f"{p.stem}.txt"), scale)
        poses.append(T_cam2_imu @ np.linalg.inv(T_world_imu))
        scan = base / "velodyne_points" / "data" / f"{p.stem}.bin"
        if scan.exists():  # some drives miss a few scans
            points = np.fromfile(scan, np.float32).reshape(-1, 4)
            depths.append(project_depth(points[points[:, 0] > 0], T_cam2_velo, K, size))
        else:
            depths.append(np.zeros(size, np.float32))
    return {"frames": frames, "K": K, "poses": np.stack(poses), "depths": np.stack(depths)}


def kitti_odometry(
    root: Path, sequence: str, size: tuple[int, int], num_frames: int, start: int = 0
) -> dict[str, object]:
    """A KITTI odometry sequence (grey camera 0) from the official ``dataset/`` layout."""
    root = Path(root) / "kitti_odom"
    seq = root / "sequences" / sequence
    img_dir = seq / "image_0"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"KITTI odometry sequence not found at {seq}")
    paths = _pick(sorted(img_dir.glob("*.png")), start, num_frames, img_dir)
    frames, native = _load_images(paths, size)
    calib = _read_calib(seq / "calib.txt")
    K, _ = _camera_from_projection(calib["P0"])
    K = resize_intrinsics(K, size[1] / native[1], size[0] / native[0])

    pose_file = root / "poses" / f"{sequence}.txt"
    if not pose_file.exists():
        raise FileNotFoundError(f"no ground-truth poses at {pose_file} (only 00-10 have them)")
    index = [int(p.stem) for p in paths]
    cam_to_world = np.loadtxt(pose_file).reshape(-1, 3, 4)[index]
    poses = np.stack([np.linalg.inv(_rigid(T[:, :3], T[:, 3])) for T in cam_to_world])

    depths = np.zeros((len(paths), *size), np.float32)
    if "Tr" in calib:
        Tr = calib["Tr"].reshape(3, 4)
        for i, p in enumerate(paths):
            scan = seq / "velodyne" / f"{p.stem}.bin"
            if scan.exists():
                points = np.fromfile(scan, np.float32).reshape(-1, 4)
                T = _rigid(Tr[:, :3], Tr[:, 3])
                depths[i] = project_depth(points[points[:, 0] > 0], T, K, size)
    return {"frames": frames, "K": K, "poses": poses, "depths": depths}


def _read_ply(path: Path) -> np.ndarray:
    """``x, y, z`` of a PLY point cloud (ascii or little-endian binary)."""
    kinds = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1"}
    kinds |= {"int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2", "char": "i1"}
    with path.open("rb") as fh:
        ascii_file, count, fields = False, 0, []
        while (line := fh.readline().decode("ascii").split()) != ["end_header"]:
            if line[:1] == ["format"]:
                ascii_file = line[1] == "ascii"
            elif line[:2] == ["element", "vertex"]:
                count = int(line[2])
            elif line[:1] == ["property"]:
                fields.append((line[2], kinds[line[1]]))
        if ascii_file:
            return np.loadtxt(fh, max_rows=count, usecols=(0, 1, 2), ndmin=2).astype(np.float32)
        data = np.frombuffer(fh.read(), np.dtype(fields), count=count)
    return np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float32)


def euroc(
    root: Path, sequence: str, size: tuple[int, int], num_frames: int, start: int = 0
) -> dict[str, object]:
    """A EuRoC sequence (cam0), undistorted. Vicon-room sequences have laser-scan depth."""
    from .data import _quat_to_matrix

    base = Path(root) / "euroc" / sequence / "mav0"
    img_dir = base / "cam0" / "data"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"EuRoC sequence not found at {base}")
    cam = yaml.safe_load((base / "cam0" / "sensor.yaml").read_text())
    fu, fv, cu, cv_ = cam["intrinsics"]
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv_], [0.0, 0.0, 1.0]])
    dist = np.array(cam["distortion_coefficients"], np.float64)
    T_body_cam = np.array(cam["T_BS"]["data"], np.float64).reshape(4, 4)

    with (base / "state_groundtruth_estimate0" / "data.csv").open() as fh:
        rows = [r[:8] for r in csv.reader(fh) if r and not r[0].startswith("#")]
    stamps = np.array([int(r[0]) for r in rows])
    states = np.array([[float(v) for v in r[1:]] for r in rows])

    # Images are named by timestamp (20 Hz); ground truth is 200 Hz and starts later.
    images = sorted(img_dir.glob("*.png"))
    times = np.array([int(p.stem) for p in images])
    nearest = np.abs(stamps[None, :] - times[:, None]).argmin(1)
    keep = np.abs(stamps[nearest] - times) < 5_000_000  # 5 ms
    images = [p for p, k in zip(images, keep, strict=True) if k]
    nearest = nearest[keep][start : start + num_frames]
    paths = _pick(images, start, num_frames, img_dir)

    poses = []
    for s in states[nearest]:
        T_world_body = _rigid(_quat_to_matrix(*s[3:7]), s[:3])
        poses.append(np.linalg.inv(T_world_body @ T_body_cam))
    frames, native = [], (0, 0)
    for p in paths:
        img = cv2.undistort(cv2.imread(str(p), cv2.IMREAD_COLOR), K, dist)
        native = img.shape[:2]
        frames.append(cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA))
    K = resize_intrinsics(K, size[1] / native[1], size[0] / native[0])

    depths = np.zeros((len(paths), *size), np.float32)
    cloud = base / "pointcloud0" / "data.ply"
    if cloud.exists():
        info = yaml.safe_load((cloud.parent / "sensor.yaml").read_text())
        T_world_cloud = np.array(info["T_WR"]["data"], np.float64).reshape(4, 4)
        points = _read_ply(cloud)

        def depth_at(pose: np.ndarray) -> np.ndarray:
            return drop_hidden_points(project_depth(points, pose @ T_world_cloud, K, size))

        # Millions of points per frame, and NumPy releases the interpreter lock on them.
        with ThreadPoolExecutor(8) as pool:
            for i, depth in enumerate(pool.map(depth_at, poses)):
                depths[i] = depth
    return {"frames": np.stack(frames), "K": K, "poses": np.stack(poses), "depths": depths}


LOADERS = {"kitti": kitti_odometry, "kitti_raw": kitti_raw, "euroc": euroc}
