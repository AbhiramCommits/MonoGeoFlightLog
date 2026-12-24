"""KITTI and EuRoC loaders on tiny trees with known geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from monogeo.data import load_sequence, load_training_sequences
from monogeo.evaluate import trajectory_from_records
from monogeo.realdata import drop_hidden_points, project_depth, resize_intrinsics
from monogeo.twoview import relative_pose

# lidar x forward, y left, z up -> camera x right, y down, z forward
R_VELO_CAM = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])


def _line(name: str, values: np.ndarray) -> str:
    return f"{name}: " + " ".join(f"{v:.12g}" for v in np.ravel(values))


@pytest.fixture
def kitti(tmp_path):
    day = tmp_path / "kitti_raw" / "2011_09_26"
    base = day / "2011_09_26_drive_0999_sync"
    for d in ("image_02/data", "oxts/data", "velodyne_points/data"):
        (base / d).mkdir(parents=True)
    P = np.array([[100.0, 0, 50, 6.0], [0, 100, 20, 0], [0, 0, 1, 0]])
    calib = ["calib_time: 09-Jan-2012", _line("R_rect_00", np.eye(3)), _line("P_rect_02", P)]
    (day / "calib_cam_to_cam.txt").write_text("\n".join(calib))
    velo = [_line("R", R_VELO_CAM), _line("T", np.zeros(3))]
    (day / "calib_velo_to_cam.txt").write_text("\n".join(velo))
    (day / "calib_imu_to_velo.txt").write_text(
        "\n".join([_line("R", np.eye(3)), _line("T", np.zeros(3))])
    )
    for i in range(3):
        cv2.imwrite(str(base / f"image_02/data/{i:010d}.png"), np.full((40, 100, 3), i, np.uint8))
        lon = np.degrees(2.0 * i / 6378137.0)  # 2 m east per frame, facing east
        values = [0.0, lon, 0, 0, 0, 0] + [0] * 24
        (base / f"oxts/data/{i:010d}.txt").write_text(" ".join(map(str, values)))
        if i != 1:  # a missing scan
            point = np.array([[10.0, 0, 0, 0], [-10.0, 0, 0, 0]], np.float32)
            point.tofile(base / f"velodyne_points/data/{i:010d}.bin")
    return tmp_path


def test_kitti_raw(kitti) -> None:
    seq = load_sequence("kitti_raw:2011_09_26_drive_0999", size=(40, 100), num_frames=9, root=kitti)
    # Driving 2 m forward brings the world 2 m closer along the optical axis.
    R, t = relative_pose(seq.poses.astype(np.float64), 0, 1)
    assert np.allclose(R, np.eye(3), atol=1e-6)
    assert np.allclose(np.ravel(t), [0, 0, -2.0], atol=1e-3)
    # The point 10 m ahead lands at x = 100 * 0.06 / 10 + 50 through the camera-2 offset.
    assert np.argwhere(seq.depths[0]).tolist() == [[20, 51]]
    assert seq.depths[0].max() == pytest.approx(10.0)
    assert not seq.depths[1].any()


def test_kitti_odometry_poses_are_inverted(tmp_path) -> None:
    root = tmp_path / "kitti_odom"
    seq_dir = root / "sequences" / "07"
    (seq_dir / "image_0").mkdir(parents=True)
    (root / "poses").mkdir()
    P = np.array([[100.0, 0, 50, 0], [0, 100, 20, 0], [0, 0, 1, 0]])
    (seq_dir / "calib.txt").write_text(_line("P0", P))
    lines = []
    for i in range(2):
        cv2.imwrite(str(seq_dir / f"image_0/{i:06d}.png"), np.zeros((40, 100), np.uint8))
        lines.append(" ".join(map(str, np.hstack([np.eye(3), [[0], [0], [1.5 * i]]]).ravel())))
    (root / "poses" / "07.txt").write_text("\n".join(lines))
    seq = load_sequence("kitti:07", size=(40, 100), num_frames=2, root=tmp_path)
    assert np.allclose(np.ravel(relative_pose(seq.poses, 0, 1)[1]), [0, 0, -1.5])


def test_euroc_matches_timestamps_and_applies_the_camera_extrinsic(tmp_path) -> None:
    base = tmp_path / "euroc" / "V9" / "mav0"
    for d in ("cam0/data", "state_groundtruth_estimate0", "pointcloud0"):
        (base / d).mkdir(parents=True)
    T_BS = np.eye(4)
    T_BS[:3, 3] = [0.1, 0, 0]
    data = ", ".join(map(str, T_BS.ravel()))
    (base / "cam0/sensor.yaml").write_text(
        f"T_BS:\n  rows: 4\n  cols: 4\n  data: [{data}]\n"
        "intrinsics: [100, 100, 50, 20]\ndistortion_coefficients: [0, 0, 0, 0]\n"
    )
    identity = ", ".join(map(str, np.eye(4).ravel()))
    (base / "pointcloud0/sensor.yaml").write_text(f"T_WR:\n  data: [{identity}]\n")
    header = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
    (base / "pointcloud0/data.ply").write_text(header + "property float z\nend_header\n0.1 0 5\n")
    t0, ms = 1403715273262142976, 1_000_000
    rows = ["#timestamp, x, y, z, qw, qx, qy, qz"]
    rows += [f"{t0 + 5 * k * ms},0,0,{0.01 * k},1,0,0,0,0,0,0" for k in range(40)]
    (base / "state_groundtruth_estimate0/data.csv").write_text("\n".join(rows))
    for k in (-10, 0, 10, 20):  # 20 Hz images; the first is before ground truth starts
        path = base / f"cam0/data/{t0 + 5 * k * ms}.png"
        cv2.imwrite(str(path), np.zeros((40, 100), np.uint8))
    seq = load_sequence("euroc:V9", size=(40, 100), num_frames=10, root=tmp_path)
    assert len(seq) == 3
    centres = np.linalg.inv(seq.poses.astype(np.float64))[:, :3, 3]
    assert np.allclose(centres, [[0.1, 0, 0], [0.1, 0, 0.1], [0.1, 0, 0.2]], atol=1e-6)
    assert seq.depths[1][20, 50] == pytest.approx(4.9, abs=1e-5)


def test_missing_real_sequence_is_an_error(tmp_path) -> None:
    for name in ("kitti:00", "kitti_raw:2011_09_26_drive_0001", "euroc:MH_01_easy"):
        with pytest.raises(FileNotFoundError):
            load_sequence(name, root=tmp_path)


def test_projection_keeps_the_nearest_point() -> None:
    K = np.array([[10.0, 0, 5], [0, 10, 5], [0, 0, 1]])
    points = np.array([[0, 0, 4.0], [0, 0, 2.0], [0, 0, 9.0], [0, 0, -1.0]])
    assert project_depth(points, np.eye(4), K, (11, 11))[5, 5] == pytest.approx(2.0)


def test_hidden_points_are_dropped() -> None:
    depth = np.zeros((20, 20), np.float32)
    depth[5, 5], depth[5, 7], depth[5, 18] = 2.0, 8.0, 8.0
    out = drop_hidden_points(depth)
    assert out[5, 5] == 2.0 and out[5, 7] == 0.0 and out[5, 18] == 8.0


def test_resized_intrinsics_keep_the_image_centre() -> None:
    K = np.array([[100.0, 0, 49.5], [0, 100, 19.5], [0, 0, 1]])
    out = resize_intrinsics(K, 0.5, 0.5)
    assert out[0, 2] == pytest.approx(24.5) and out[1, 2] == pytest.approx(9.5)


def test_training_sequences_skip_a_parked_camera(kitti) -> None:
    name = "kitti_raw:2011_09_26_drive_0999"
    data = {"train_sequences": [name], "data_root": str(kitti), "height": 40, "width": 100}
    cfg = {"data": data | {"min_baseline": 0.5}}
    assert load_training_sequences(cfg, 0)[0][1] == [1]
    cfg["data"]["min_baseline"] = 5.0
    assert load_training_sequences(cfg, 0)[0][1] == []


def test_failed_pair_does_not_shift_the_trajectory() -> None:
    step = np.eye(4)
    step[2, 3] = -1.0
    ok = {"ok": True, "T_est": step.tolist()}
    path = trajectory_from_records([ok, {"ok": False}, ok])
    z = [np.linalg.inv(p)[2, 3] for p in np.array(path["poses"])]
    assert z == [0.0, 1.0, 1.0, 2.0] and path["failed_pairs"] == 1
