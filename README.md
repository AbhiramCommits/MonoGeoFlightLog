# MonoGeoFlightLog

Depth and camera motion from a single moving camera, on drives (KITTI) and drone flights (EuRoC).
Three methods are scored on the same frames: classical two-view geometry (SIFT, essential matrix,
triangulation), a self-supervised depth and motion network (Monodepth2 style), and a small
two-view pointmap network (DUSt3R style). The depth network also runs from C++ through ONNX.

Real-data numbers: NVIDIA A40, PyTorch, OpenCV 4.6. Synthetic numbers: Apple M3 CPU, OpenCV 4.10.

## Results on real data

The networks were trained on 13 KITTI drives (5,538 frame triplets, 20 epochs, 128 x 416 pixels;
27 minutes for depth and motion, 23 for the pointmap) and tested on 8 other drives of the Eigen
test split. EuRoC was never trained on. Error is AbsRel, the mean of |predicted - true| / true
against lidar or laser scans, after one median scale per frame; lower is better.

| Method (trained on) | KITTI, 2,546 pairs | EuRoC, 4,541 pairs | Pixels with depth |
|---|---|---|---|
| Classical two-view | 0.164 | 0.363 | 1.9 % / 0.07 % |
| Self-supervised (KITTI) | **0.136** | **0.219** | all |
| Pointmap (KITTI) | 0.192 | 0.412 | all |
| Self-supervised (synthetic) | 0.421 | 0.287 | all |
| Pointmap (synthetic) | 0.518 | 0.434 | all |

The classical error covers only the few pixels where a feature was matched, so it is not directly
comparable with the others.

| Median error per frame pair | KITTI rotation | KITTI direction | EuRoC rotation | EuRoC direction |
|---|---|---|---|---|
| Classical two-view | 0.14° | 3.0° | **0.46°** | **47°** |
| Self-supervised (KITTI) | **0.10°** | **0.9°** | 0.87° | 69° |
| Pointmap (KITTI) | 0.70° | 7.9° | 5.62° | 80° |

No method finds the direction of motion in the drone flights from consecutive frames: at 20 Hz the
drone moves about 2 to 5 cm between them.

**Scale.** One camera cannot tell how large the world is. Without a scale the KITTI network is
useless (AbsRel 0.96 on every test drive). A single factor per drive brings it to 0.12-0.17, and a
factor per frame gains at most 0.02 more, because the factor varies by only 2-6 % within a drive.
On EuRoC it varies by about 15 %, and one factor per flight gives 0.25-0.26 against 0.21-0.23.

**C++.** On 32 real frames the C++ program differs from PyTorch by at most 3e-5, or 2.4 millionths
of the largest depth. Speed depends on the machine: with 4 threads C++ takes 98 ms against 45 ms for
PyTorch on the server (Xeon, OpenCV 4.6), and 22.7 ms against 29.9 ms on the M3 (OpenCV 4.10).

Files: [metrics](results/real/metrics.json) (every drive and flight),
[C++ comparison](results/real/cpp_parity.json), [depth training](results/real/train_depth.json),
[pointmap training](results/real/train_pointmap.json).

## Results on synthetic data

A renderer with exact depth and poses covers what the real sets cannot: calibration against known
values and controlled image damage. On the held-out part of the flight they were trained on, the
networks look far better than they are: AbsRel 0.052 and 0.043, against 0.42 and 0.52 for the same
weights on KITTI. All tables are in [results/RESULTS.md](results/RESULTS.md).

![Error as image damage gets worse](results/figures/corruption_curves.png)

## What was checked

- Tested: the camera model, losses, metrics, loaders and scale alignment (unit tests); C++ output
  against PyTorch (CTest in CI, and the 32 real frames).
- Real data: everything in the first section. No test drive was used in training or for choosing
  settings.
- Not tested: real-time use, a flight outside a motion-capture room, KITTI odometry sequences
  (there is a loader), pretrained DUSt3R or MASt3R weights, and the optional LibTorch build.

## Run it

Python 3.11. The synthetic pipeline needs no download.

```bash
pip install -e ".[dev]"
pytest -q
bash scripts/reproduce.sh        # synthetic results; SKIP_CPP=1 without OpenCV for C++ and CMake
```

Real data (a GPU is needed for training in reasonable time):

```bash
python scripts/fetch_data.py --dataset kitti_raw     # every drive in configs/kitti.yaml
python scripts/fetch_data.py --dataset euroc         # Vicon Room 1, 6 GB
monogeo train-depth --config configs/kitti.yaml
monogeo train-pointmap --config configs/kitti.yaml
python scripts/run_real.py eval
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
python scripts/run_real.py cpp
```

| Path | Contents |
|---|---|
| `src/monogeo/realdata.py`, `synth.py` | KITTI and EuRoC loaders; synthetic renderer |
| `src/monogeo/calib.py`, `twoview.py` | Calibration; classical two-view geometry |
| `src/monogeo/models/`, `losses.py`, `geometry.py` | Networks, photometric loss, differentiable camera |
| `src/monogeo/compare.py`, `metrics.py` | The comparison, depth and trajectory metrics |
| `cpp/` | C++17 inference with `cv::dnn` and its test |

## Limitations

- One training run per network, at low resolution. Published models use more data and larger images.
- The pointmap network has 1.7 M parameters and no pretraining. It says little about DUSt3R itself.
- The per-frame scale comes from the true depth. A real system needs another source for it, such as
  wheel speed, an IMU or a known camera height.
- KITTI is licensed CC BY-NC-SA 3.0, so neither its images nor weights trained on it are included.

## What I learned

- A good score on held-out frames of the same synthetic flight said nothing about real images. The
  error grew eight to twelve times on KITTI.
- Code that has never seen real files is not finished. Moving to KITTI and EuRoC turned up mistakes
  in the loaders, the auto-mask batching and the order of the pose network's inputs.
- Within one drive the network's scale is steady, so a single known distance fixes most of it.
- C++ is not faster by itself. The same graph won on one machine and lost by half on another.
- My first evaluation was slow because every method projected the same laser scan again for every
  frame: 3 of 55 parts took 28 minutes. With one shared copy per flight and the networks on the GPU,
  all 55 took 26 minutes.

## License

MIT
