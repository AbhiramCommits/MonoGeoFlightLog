"""Data layer: synthetic and real sequences behind one interface.

The pipeline only ever consumes :class:`Sequence` objects. A sequence carries
frames, ground-truth depth, ground-truth poses, intrinsics and distortion, so
downstream code neither knows nor cares whether the numbers came from the
deterministic synthetic renderer in :mod:`monogeo.synth` or from a KITTI or
EuRoC recording (:mod:`monogeo.realdata`).

Synthetic sequences are cached to ``data/cache/`` as ``.npz`` files because
rendering is the only slow part of dataset construction.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from collections.abc import Sequence as TypingSequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from . import synth
from .realdata import LOADERS

__all__ = [
    "SYNTHETIC_KINDS",
    "Sequence",
    "SequenceDataset",
    "load_sequence",
    "load_training_sequences",
    "slice_sequence",
    "splits",
    "to_tensor",
]

#: Trajectory kinds produced by the synthetic renderer.
SYNTHETIC_KINDS = ("forward", "orbit", "descent")

#: Default render resolution (height, width) -- kept small so CPU training is
#: minutes rather than hours.
DEFAULT_SIZE = (128, 416)


# --------------------------------------------------------------------------- #
# sequence container
# --------------------------------------------------------------------------- #
@dataclass
class Sequence:
    """A monocular flight log with ground truth.

    Attributes:
        name: Identifier, e.g. ``"forward"`` or ``"kitti:00"``.
        source: Where the data came from: ``"synthetic"``, ``"kitti"``,
            ``"kitti_raw"`` or ``"euroc"``.
        frames: ``(T, H, W, 3)`` uint8 RGB frames.
        depths: ``(T, H, W)`` float32 ground-truth camera-frame depth in metres
            (``0`` where unknown).
        poses: ``(T, 4, 4)`` float32 world->camera transforms.
        K: ``(3, 3)`` float64 intrinsics.
        dist: ``(5,)`` float64 OpenCV-order distortion coefficients.
        meta: Provenance and loader details recorded for the results files.
    """

    name: str
    source: str
    frames: np.ndarray
    depths: np.ndarray
    poses: np.ndarray
    K: np.ndarray
    dist: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.frames.shape[0])

    def __getitem__(self, index: int) -> np.ndarray:
        """Return frame ``index`` as ``(H, W, 3)`` uint8."""
        return self.frames[index]

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return int(self.frames.shape[1])

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return int(self.frames.shape[2])

    def dataset(self, **kwargs: Any) -> SequenceDataset:
        """Wrap this sequence in a :class:`SequenceDataset`."""
        return SequenceDataset(self, **kwargs)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable description used in results files."""
        valid = self.depths > 0
        return {
            "name": self.name,
            "source": self.source,
            "num_frames": len(self),
            "height": self.height,
            "width": self.width,
            "K": np.asarray(self.K, float).tolist(),
            "dist": np.asarray(self.dist, float).tolist(),
            "depth_valid_ratio": float(valid.mean()) if valid.size else 0.0,
            "depth_median_m": float(np.median(self.depths[valid])) if valid.any() else 0.0,
            **({"meta": self.meta} if self.meta else {}),
        }


# --------------------------------------------------------------------------- #
# synthetic sequences
# --------------------------------------------------------------------------- #
def _cache_path(
    root: Path, name: str, size: tuple[int, int], n: int, seed: int, fov: float
) -> Path:
    return root / "cache" / f"synth_{name}_{size[0]}x{size[1]}_n{n}_s{seed}_f{fov:g}.npz"


def _render_synthetic(
    kind: str,
    size: tuple[int, int] = DEFAULT_SIZE,
    n: int = 48,
    seed: int = 0,
    fov_deg: float = 62.0,
    dist: TypingSequence[float] | None = None,
    root: str | os.PathLike[str] = "data",
    cache: bool = True,
    scene_seed: int | None = None,
) -> Sequence:
    """Render a synthetic flight log, optionally caching the result on disk."""
    height, width = int(size[0]), int(size[1])
    dist_vec = np.asarray(synth.DEFAULT_DIST if dist is None else dist, np.float64)
    scene_seed = seed if scene_seed is None else scene_seed

    root_path = Path(root)
    cache_file = _cache_path(root_path, kind, (height, width), n, seed, fov_deg)

    if cache and cache_file.exists():
        with np.load(cache_file) as z:
            return Sequence(
                name=kind,
                source="synthetic",
                frames=z["frames"],
                depths=z["depths"].astype(np.float32),
                poses=z["poses"].astype(np.float32),
                K=z["K"].astype(np.float64),
                dist=z["dist"].astype(np.float64),
                meta={"cached": True, "cache_file": str(cache_file)},
            )

    K = synth.default_intrinsics(width, height, fov_deg)
    scene = synth.make_scene(scene_seed)
    poses = synth.make_trajectory(kind, n=n)
    frames, depths, poses = synth.render_sequence(scene, poses, K, dist_vec, (height, width))

    if cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_file, frames=frames, depths=depths, poses=poses, K=K, dist=dist_vec
        )

    return Sequence(
        name=kind,
        source="synthetic",
        frames=frames,
        depths=depths,
        poses=poses,
        K=K,
        dist=dist_vec,
        meta={"cached": False, "scene_seed": scene_seed, "fov_deg": fov_deg},
    )


def _quat_to_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return np.eye(3)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


# --------------------------------------------------------------------------- #
# public loader
# --------------------------------------------------------------------------- #
def load_sequence(
    name: str = "forward",
    size: tuple[int, int] = DEFAULT_SIZE,
    num_frames: int = 48,
    seed: int = 0,
    root: str | os.PathLike[str] = "data",
    cache: bool = True,
    fov_deg: float = 62.0,
    distortion: TypingSequence[float] | None = None,
    speed: float | None = None,
    altitude: float | None = None,
    verbose: bool = True,
) -> Sequence:
    """Load a real sequence or render a synthetic one.

    ``name`` selects the source:

    * ``"forward"`` / ``"orbit"`` / ``"descent"`` -> synthetic renderer
      (deterministic in ``seed``).
    * ``"kitti_raw:<drive>"`` -> KITTI raw under ``<root>/kitti_raw``.
    * ``"kitti:<seq>"`` -> KITTI odometry under ``<root>/kitti_odom``.
    * ``"euroc:<seq>"`` -> EuRoC MAV under ``<root>/euroc``.

    A real sequence that is missing raises ``FileNotFoundError``.

    Args:
        name: Sequence specifier (see above).
        size: ``(height, width)`` for every frame.
        num_frames: Number of frames to load or render.
        seed: Seed for the synthetic renderer.
        root: Directory searched for real datasets and used for the render cache.
        cache: Whether to cache synthetic sequences as ``.npz``.
        fov_deg: Horizontal field of view of the synthetic camera.
        distortion: Synthetic distortion coefficients (defaults to
            :data:`monogeo.synth.DEFAULT_DIST`).
        speed: Optional override of the synthetic forward speed.
        altitude: Optional override of the synthetic starting altitude.
        verbose: Print which source was used.

    Returns:
        A :class:`Sequence`.

    Raises:
        ValueError: If ``name`` is an unknown synthetic kind and is not a valid
            real-sequence specifier.
    """
    kind, _, sequence = name.partition(":")
    if kind in LOADERS:
        data = LOADERS[kind](Path(root), sequence, (int(size[0]), int(size[1])), int(num_frames))
        if verbose:
            print(f"[monogeo.data] loaded {name} from {root}")
        return Sequence(
            name=name,
            source=kind,
            frames=data["frames"],
            depths=data["depths"],
            poses=data["poses"].astype(np.float32),
            K=data["K"],
            dist=np.zeros(5, np.float64),
            meta={"root": str(root), "has_depth_gt": bool(data["depths"].any())},
        )

    if name not in SYNTHETIC_KINDS:
        raise ValueError(
            f"unknown sequence {name!r}; expected one of {SYNTHETIC_KINDS} or <{'|'.join(LOADERS)}>:<sequence>"
        )

    # Honour speed/altitude overrides by bypassing the cache when they are set.
    if speed is None and altitude is None and cache:
        seq = _render_synthetic(
            name,
            size=size,
            n=int(num_frames),
            seed=seed,
            fov_deg=fov_deg,
            dist=distortion,
            root=root,
            cache=True,
        )
        if verbose:
            cached = "cache" if seq.meta.get("cached") else "fresh render"
            print(f"[monogeo.data] using synthetic renderer ({name}, {cached}, seed={seed})")
        return seq

    height, width = int(size[0]), int(size[1])
    dist_vec = np.asarray(synth.DEFAULT_DIST if distortion is None else distortion, np.float64)
    K = synth.default_intrinsics(width, height, fov_deg)
    scene = synth.make_scene(seed)
    poses = synth.make_trajectory(
        name,
        n=num_frames,
        **(
            {}
            if speed is None and altitude is None
            else {
                **({"speed": speed} if speed is not None else {}),
                **({"altitude": altitude} if altitude is not None else {}),
            }
        ),
    )
    frames, depths, poses = synth.render_sequence(scene, poses, K, dist_vec, (height, width))
    if verbose:
        print(f"[monogeo.data] using synthetic renderer ({name}, uncached, seed={seed})")
    return Sequence(
        name=name,
        source="synthetic",
        frames=frames,
        depths=depths,
        poses=poses,
        K=K,
        dist=dist_vec,
        meta={"cached": False, "scene_seed": seed, "fov_deg": fov_deg},
    )


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def slice_sequence(seq: Sequence, start: int = 0, stop: int | None = None) -> Sequence:
    """Return a new :class:`Sequence` covering frames ``[start, stop)``.

    Poses are absolute world->camera transforms, so slicing a trajectory keeps
    every relative pose between the retained frames exact. That makes a
    held-out *frame* split of one flight a legitimate evaluation set.

    Args:
        seq: Source sequence.
        start: First frame index to keep.
        stop: Exclusive end index; defaults to the end of the sequence.

    Returns:
        A sliced :class:`Sequence` with the same intrinsics and distortion.

    Raises:
        ValueError: If the requested range is empty or out of bounds.
    """
    n = len(seq)
    lo = int(start)
    hi = n if stop is None else int(stop)
    lo = max(0, min(lo, n))
    hi = max(0, min(hi, n))
    if hi - lo < 1:
        raise ValueError(f"empty slice [{lo}, {hi}) of a {n}-frame sequence")
    meta = dict(seq.meta)
    meta["slice"] = [lo, hi]
    meta["parent_frames"] = n
    return Sequence(
        name=f"{seq.name}[{lo}:{hi}]",
        source=seq.source,
        frames=seq.frames[lo:hi],
        depths=seq.depths[lo:hi],
        poses=seq.poses[lo:hi],
        K=seq.K,
        dist=seq.dist,
        meta=meta,
    )


def load_training_sequences(cfg: dict[str, Any], seed: int, verbose: bool = False) -> list[tuple]:
    """``(sequence, target_indices)`` pairs to train on.

    ``data.train_sequences`` lists whole sequences; every frame that moved is a
    target, because a static camera gives self-supervision nothing to learn from.
    Without it, the first 70% of ``data.sequence`` is used.
    """
    from .cli import cfg_get

    size = (int(cfg_get(cfg, "data.height", 128)), int(cfg_get(cfg, "data.width", 416)))
    names = cfg_get(cfg, "data.train_sequences", None)
    out = []
    for name in names or [cfg_get(cfg, "data.sequence", "forward")]:
        seq = load_sequence(
            name,
            size=size,
            num_frames=int(cfg_get(cfg, "data.num_frames", 48)),
            seed=seed,
            root=cfg_get(cfg, "data.data_root", "data"),
            cache=bool(cfg_get(cfg, "data.cache", True)),
            fov_deg=float(cfg_get(cfg, "synth.fov_deg", 62.0)),
            distortion=cfg_get(cfg, "synth.distortion", None),
            verbose=verbose,
        )
        if names:
            centres = np.stack([np.linalg.inv(p)[:3, 3] for p in seq.poses.astype(np.float64)])
            step = np.linalg.norm(np.diff(centres, axis=0), axis=1)
            minimum = float(cfg_get(cfg, "data.min_baseline", 0.0))
            idx = [i for i in range(1, len(seq) - 1) if min(step[i - 1], step[i]) > minimum]
        else:
            idx = list(range(1, min(max(4, int(0.7 * len(seq))), len(seq) - 1)))
        out.append((seq, idx))
    return out


def splits(seq: Sequence, held_out_fraction: float = 0.7) -> tuple[list[int], list[int]]:
    """Split a sequence's frame indices into ``(train, held_out)``.

    Args:
        seq: Sequence to split.
        held_out_fraction: Fraction of frames (from the front) used for training.

    Returns:
        ``(train_indices, held_out_indices)`` where the held-out indices are the
        tail of the sequence. The boundary frame is dropped from the held-out
        side so that no training frame is adjacent to it.
    """
    n = len(seq)
    cut = max(2, min(n - 1, int(round(float(held_out_fraction) * n))))
    train = list(range(1, cut))
    held = list(range(cut + 1, n - 1))
    return train, held


def to_tensor(array: np.ndarray) -> torch.Tensor:
    """Convert a numpy array to a contiguous float32 tensor.

    Args:
        array: Any numpy array.

    Returns:
        A float32 tensor sharing no memory with ``array``.
    """
    return torch.from_numpy(np.ascontiguousarray(array)).float()


class SequenceDataset(Dataset):
    """Training/eval triplets ``(target, sources, K, GT depth, GT pose)``.

    Each item is a dictionary:

    ==================  ==========================  =========================
    key                 shape                       meaning
    ==================  ==========================  =========================
    ``target``          ``(3, H, W)``               target frame, RGB in [0, 1]
    ``sources``         ``(2, 3, H, W)``            +/-1 frames, RGB in [0, 1]
    ``K``               ``(3, 3)``                  intrinsics
    ``inv_K``           ``(3, 3)``                  ``inv(K)``
    ``depth``           ``(1, H, W)``               GT camera-frame depth (m)
    ``pose``            ``(4, 4)``                  target world->camera
    ``source_poses``    ``(2, 4, 4)``               source world->camera
    ``rel_poses``       ``(2, 4, 4)``               target->source transforms
    ``index``           scalar                      target frame index
    ==================  ==========================  =========================

    Invalid target frames (index 0 and ``T-1``, which have no +/-1 neighbours)
    are dropped, so ``len(dataset) == T - 2`` before ``max_samples`` clamping.
    """

    def __init__(
        self,
        sequence: Sequence,
        frame_ids: TypingSequence[int] = (0, -1, 1),
        max_samples: int | None = None,
        indices: TypingSequence[int] | None = None,
        augment: bool = False,
    ) -> None:
        """Build the triplet index list.

        Args:
            sequence: Sequence to sample from.
            frame_ids: Target-relative neighbour offsets. Only ``-1``/``+1`` can
                be used as sources; ``0`` marks the target.
            max_samples: Optional cap on the number of triplets (for CPU budget).
            indices: Explicit list of target frame indices to use.
            augment: Apply horizontal flip augmentation (training only).
                The intrinsics are unchanged by a horizontal flip only if it is
                paired with a principal-point shift, so this is left off by
                default and documented rather than silently wrong.
        """
        self.sequence = sequence
        self.frame_ids = tuple(frame_ids)
        self.augment = augment
        self.sources_ids = [f for f in self.frame_ids if f != 0]
        n = len(sequence)

        if indices is not None:
            valid = [int(i) for i in indices if 0 <= int(i) < n]
        else:
            valid = [i for i in range(n) if all(0 <= i + f < n for f in self.frame_ids)]
        if max_samples is not None:
            valid = valid[: int(max_samples)]
        self.indices = valid
        if len(self.indices) == 0:
            raise ValueError(
                f"sequence {sequence.name!r} has {n} frames, too few for frame_ids={self.frame_ids}"
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, item: int) -> dict[str, Any]:
        """Return the triplet whose target frame is ``self.indices[item]``."""
        i = self.indices[item]
        seq = self.sequence

        def frame(idx: int) -> np.ndarray:
            """Frame ``idx`` as ``(H, W, 3)`` float32 in ``[0, 1]``."""
            return seq.frames[idx].astype(np.float32) / 255.0

        target = frame(i)
        sources = np.stack([frame(i + f) for f in self.sources_ids], 0)
        if self.augment:
            target = target[:, ::-1].copy()
            sources = sources[:, :, ::-1].copy()

        K = np.asarray(seq.K, np.float64)
        inv_K = np.linalg.inv(K)

        pose = np.asarray(seq.poses[i], np.float64)
        source_poses = np.stack(
            [np.asarray(seq.poses[i + f], np.float64) for f in self.sources_ids], 0
        )
        # target->source rigid transform: X_src = T_rel @ X_target
        rel = np.stack([sp @ np.linalg.inv(pose) for sp in source_poses], 0)

        depth = np.asarray(seq.depths[i], np.float32)

        return {
            "target": torch.from_numpy(target.transpose(2, 0, 1).copy()),
            "sources": torch.from_numpy(sources.transpose(0, 3, 1, 2).copy()),
            "K": to_tensor(K),
            "inv_K": to_tensor(inv_K),
            "depth": torch.from_numpy(depth[None].copy()),
            "pose": to_tensor(pose),
            "source_poses": to_tensor(source_poses),
            "rel_poses": to_tensor(rel),
            "offsets": torch.tensor(self.sources_ids),
            "index": int(i),
        }
