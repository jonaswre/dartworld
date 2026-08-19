# Dartworld

Linux/PyTorch training pipeline for a calibration-free physical dartboard world model.
It consumes on-demand snapshots produced by
[`autodarts-nixos`](https://github.com/jonaswre/autodarts-nixos), uses three stable
camera views as input, and predicts an unordered set of physical darts in a
board-centric coordinate system.

> [!IMPORTANT]
> This repository is an executable research baseline, not yet a replacement for
> Autodarts Detection. Exact tip coordinates are Autodarts teacher labels. Shaft
> directions are pseudo-labels reconstructed from its per-camera `imageLine`
> detections and stored camera geometry.

## What is implemented

- Strict snapshot validation. Incomplete archives, missing files, count
  mismatches, unsafe paths, and archives without a final completion manifest are
  rejected before training.
- Stable `before`, `after`, and periodic world states assembled as synchronized
  three-camera inputs. Transition images are excluded from the first baseline.
- Setup-level train/validation/test partitions. A physical camera installation
  can never appear in more than one partition.
- Shared-weight camera encoder, permutation-safe multi-view transformer fusion,
  and a DETR-style set decoder with configurable object queries.
- Presence, exact board-tip `(x,y)`, 3D direction, per-camera tip-to-flight line,
  and per-camera board-homography heads.
- Hungarian set matching, masked pseudo-label losses, evaluation metrics in
  millimetres/degrees, checkpoints, and ONNX export for a future Go inference
  service.
- A complete synthetic recorder-snapshot user journey in CI: validate → load
  three views → train → save → reload → evaluate.

The model deliberately predicts coordinates rather than score classes. Segment
names, doubles, trebles, and bull are derived deterministically from the final
coordinates.

## Architecture

```text
three stable RGB camera images
             │
       shared CNN encoder
             │
   geometry-aware view tokens ────── board homography heads
             │
  permutation-safe transformer fusion
             │
      learned physical-dart queries
             │
  presence · tip xy · direction xyz · view lines
```

The model accepts exactly three views but does not attach a semantic “left”,
“right”, or “top” identity to a camera. Training randomly permutes view order;
homography and line targets are permuted with it.

## Linux setup

Python is required only on the separate training workstation. The Autodarts
appliance and eventual production inference path remain NixOS/Go.

```bash
git clone https://github.com/jonaswre/dartworld.git
cd dartworld
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,onnx]'
pytest
```

For NVIDIA or AMD acceleration, install the correct PyTorch build for the
workstation first, following the
[official PyTorch selector](https://docs.pytorch.org/get-started/locally/), and
then install this project.

## Get a dataset snapshot

On a trusted LAN, replace the address with the appliance IP:

```bash
dartworld fetch \
  http://192.168.50.28:8090/api/export/webdataset.tar \
  data/dartworld-dataset.tar
```

The file is downloaded to a temporary sibling, fully validated, and then moved
into place atomically. The recorder dashboard is intentionally unauthenticated;
never expose port 8090 to the internet.

Inspect the usable data:

```bash
dartworld inspect data/dartworld-dataset.tar
```

Create and review a persistent setup split before a real training run:

```bash
dartworld split data/dartworld-dataset.tar splits.json --seed 17
cat splits.json
```

With only one physical setup, every state is assigned to training. That can
prove the pipeline but cannot measure calibration-free generalization. Collect
multiple independent boards/camera placements before treating validation
results as meaningful.

## Train and evaluate

```bash
dartworld train data/dartworld-dataset.tar \
  --splits splits.json \
  --output runs/baseline/world.pt \
  --epochs 50 \
  --batch-size 8 \
  --image-size 512 \
  --device cuda

dartworld evaluate \
  data/dartworld-dataset.tar \
  runs/baseline/world.pt \
  --split validation \
  --device cuda
```

Reported behavior includes exact world-count accuracy, false positives and
negatives, mean/median/p95 tip error, percentages within 2/5/10 mm, and mean
shaft-angle error where direction supervision exists.

Export the inference contract:

```bash
dartworld export-onnx \
  runs/baseline/world.pt \
  runs/baseline/world.onnx
```

This produces `world.onnx` plus `world.onnx.json`, which documents tensor names,
shapes, normalization, query count, and image size for the Go consumer.

### Why PyTorch instead of native Mojo training?

Mojo 1.0 is promising for optimized inference and custom CPU/GPU kernels, but
the stable MAX workflow currently trains in PyTorch and targets MAX Graph at
inference. Calling PyTorch from Mojo would still require CPython and the Python
packages. Dartworld therefore keeps PyTorch for offline training and uses ONNX
as a portable boundary. See
[`docs/decisions/0001-training-stack.md`](docs/decisions/0001-training-stack.md)
for the decision and the conditions under which it should be revisited.

## Training roadmap

1. Establish the oracle-geometry upper bound using the stored homography and
   direction supervision.
2. Measure leave-one-setup-out performance of the learned homography head.
3. Add explicit board-landmark heatmaps and differentiable reprojection loss.
4. Add camera dropout and automatic multi-frame pose stabilization.
5. Audit a manually measured test set so performance is not judged only against
   the Autodarts teacher that generated the training labels.
6. Quantize the ONNX model and benchmark ONNX Runtime, OpenVINO, and Mojo/MAX on
   the Beelink N100 before wiring the winner into the Go world-state service.

## Dataset privacy

Camera images can include private surroundings. Snapshots, checkpoints, ONNX
files, and run output are ignored by Git and must not be committed. Only source,
tests, and synthetic fixtures belong in this public repository.

## License

MIT
