# Real-World Validation Protocol — Upgrade 4

## Overview

This document specifies the complete real-world data collection and evaluation
protocol for MC-AWPF using printed ArUco boards and 3 cameras.

## Hardware Setup

### Cameras
- **Camera 0**: Laptop webcam (e.g. 720p, ~60°FoV)
- **Camera 1**: Phone A (e.g. rear camera, standard lens)
- **Camera 2**: Phone B or secondary webcam

### ArUco Board
- Print `outputs/board/aruco_gridboard_300dpi.png` on A4 at 100% scale
- Board: 3×2 GridBoard, DICT_4X4_50, marker_size=5cm, sep=1.2cm
- Board physical dimensions: ~20cm × 13cm
- Mount flat on rigid backing (cardboard or foam board)

### Camera Placement
- All 3 cameras observe the board simultaneously
- Camera 0: frontal, 40–80cm range, 0° angle
- Camera 1: offset 15–20cm left, slight inward rotation (~15°)
- Camera 2: offset 15–20cm right, slight inward rotation (~15°)
- Fix all cameras on tripods or stable mounts

## Calibration Procedure

Run for each camera independently:
```bash
python reproducibility/real_world/camera_calibration.py \
    --camera-id 0 --output real_world_data/calibrated/cam0.npz

python reproducibility/real_world/camera_calibration.py \
    --camera-id 1 --output real_world_data/calibrated/cam1.npz

python reproducibility/real_world/camera_calibration.py \
    --camera-id 2 --output real_world_data/calibrated/cam2.npz
```

Print a 9×7 checkerboard (25mm squares). Capture 20+ images per camera
from different angles. Verify reproj_err < 0.5px.

## Rig Calibration

Determine the relative poses (T_cw) between cameras:
```bash
python reproducibility/real_world/camera_calibration.py \
    --mode rig --cams 0 1 2 \
    --output real_world_data/calibrated/rig.json
```

## Data Collection Experiments

### Experiment A: Baseline
- Board stationary at 50cm from Camera 0, frontal
- Capture 30 synchronized frames from all 3 cameras
- Ground truth: manual measurement or motion capture

### Experiment B: Distance Sweep
- Distances: 30, 40, 50, 60, 80cm
- 10 frames per distance, all cameras
- No degradation

### Experiment C: Blur (Defocus)
- Move board slightly out of focus on camera 1 only
- Levels: none, mild, heavy
- 10 frames per level

### Experiment D: Partial Occlusion
- Occlude 1, 2, 3 markers on the board with white paper
- 10 frames per occlusion level

### Experiment E: Lighting Variation
- Normal indoor, dim, bright backlight, one-sided shadow
- 10 frames per condition

### Experiment F: Multi-Camera Dropout
- Intentionally cover camera 1 lens, then camera 2
- 10 frames per dropout condition

## Data Structure

```
real_world_data/
├── raw/
│   ├── expA_baseline/
│   │   ├── cam0_frame_001.jpg  ...
│   │   ├── cam1_frame_001.jpg  ...
│   │   └── cam2_frame_001.jpg  ...
│   ├── expB_distance/
│   ├── expC_blur/
│   ├── expD_occlusion/
│   ├── expE_lighting/
│   └── expF_dropout/
├── calibrated/
│   ├── cam0.npz
│   ├── cam1.npz
│   ├── cam2.npz
│   └── rig.json
├── processed/
└── results/
    └── real_world_results.csv
```

## Evaluation

After data collection:
```bash
python reproducibility/real_world/evaluate_real_data.py \
    --rig real_world_data/calibrated/rig.json \
    --data real_world_data/raw/ \
    --output real_world_data/results/
```

The script runs all methods (single_best, unweighted_average, estimate_pose_board,
sc_awpf, mc_awpf) on all collected frames and generates:
- `real_world_results.csv`: per-frame results for all methods
- `real_world_summary.csv`: mean/std per condition per method
- `real_world_figures/`: one figure per experiment

## Ground Truth

Without motion capture, use a calibrated ruler to measure board-to-camera distance
(for translation Z error) and a protractor for angle (for rotation error). This
gives approximate ground truth sufficient for relative comparison between methods.

With motion capture (Optitrack/Vicon): attach reflective markers to board,
record synchronized 6-DoF ground truth.
