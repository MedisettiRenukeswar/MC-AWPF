# MC-AWPF: Multi-Camera Adaptive Weighted Pose Fusion

**Robust 6-DoF ArUco board pose estimation using reliability-weighted fusion across multiple synchronised cameras.**

[![arXiv](https://img.shields.io/badge/arXiv-cs.CV-b31b1b)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7%2B-green)](https://opencv.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What is MC-AWPF?

MC-AWPF scores each camera observation with a **four-factor reliability model** (reprojection error, marker visibility, viewing angle, marker area), rejects cross-camera outliers via **MAD-based RANSAC**, and fuses all surviving estimates via **reliability-weighted Fréchet averaging on SO(3)×ℝ³**.

**Key results (verified, n=15 trials per condition):**
- **89–92% translation error reduction** over unweighted multi-camera averaging
- **40% reduction** over single-camera `estimatePoseBoard` under heavy blur + 3 occlusions
- All comparisons significant: p ≤ 0.016, Cohen's d > 10, Cliff's δ = 1.0

---

## Live Demo — Two Windows

```bash
pip install opencv-contrib-python numpy scipy
python mc_awpf_live.py
```

**Window 1 — Camera Feeds:** All camera tiles with detected marker outlines, per-camera 3D axes, and reliability bars.

**Window 2 — Fused Pose:** Live X/Y/Z (cm) and Roll/Pitch/Yaw (°) readout that updates in real time as you move the board.

### With phones (3 cameras)
Install **IP Webcam** (Android) or **EpocCam** (iOS), connect to same Wi-Fi:
```bash
python mc_awpf_live.py \
    --cam0 0 \
    --cam1 http://192.168.1.101:8080/video \
    --cam2 http://192.168.1.102:8080/video
```

---

## Results

### Translation Error vs Pixel Noise
![Noise Study](figures/fig1_noise_v3.png)

### Combined Stress Test (Blur + Noise + Occlusion)
![Combined Stress](figures/fig4_combined_v3.png)

### Weighting Benefit — MC-AWPF vs Unweighted Average
![Weighting Benefit](figures/fig6_weighting_benefit.png)

### Effect Size Heatmap (Cohen's d)
![Effect Sizes](figures/fig5_effect_size_heatmap.png)

---

## Numerical Summary

| Method | Clean (cm) | Noise σ=40 | Heavy blur + 3 occ |
|--------|:----------:|:----------:|:------------------:|
| Single-Best | 9.39 | 8.59 | 8.75 |
| Unweighted Avg. | 1.944 | 1.908 | 2.081 |
| Board PnP (OpenCV) | 0.172 | 0.225 | 1.312 |
| SC-AWPF | ~8.4 | — | — |
| **MC-AWPF (ours)** | **0.147** | **0.197** | **0.792** |

All p ≤ 0.016 (Wilcoxon signed-rank), Cohen's d > 10, Cliff's δ = 1.0.

---

## Repository Structure

```
MC-AWPF/
├── mc_awpf_live.py              ← Live demo (START HERE)
├── mc_awpf/
│   ├── mc_awpf.py               ← Core algorithm
│   └── mc_synthetic_scene.py    ← Synthetic 3-camera rig
├── pose_fusion.py               ← Fusion logic
├── synthetic_scene.py           ← Board renderer
├── utils.py                     ← Helpers
├── camera_sources.py            ← Thread-safe camera reader
├── calibrate_cameras.py         ← Intrinsics + extrinsics
├── generate_aruco_board.py      ← Print-ready board generator
├── run_one_condition.py         ← Single experiment condition
├── run_all_conditions.sh        ← Reproduce all 34 conditions
├── experiments_v3/results/      ← Verified results (n=15/condition)
├── figures/                     ← Publication figures
├── tables/                      ← Publication tables (CSV)
├── paper/                       ← LaTeX source
├── reproducibility/real_world/  ← Real-world data collection scripts
├── docs/                        ← Statistical analysis reports
├── tests/                       ← Unit tests
├── outputs/board/               ← Printable ArUco board (PNG + PDF)
├── HOW_TO_RUN.md                ← Step-by-step guide
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/MedisettiRenukeswar/MC-AWPF.git
cd MC-AWPF
pip install -r requirements.txt
```

---

## Print the Board

```bash
python generate_aruco_board.py
```
Or use the pre-generated file: `outputs/board/aruco_gridboard_300dpi.png`

Print at **100% scale** on A4 paper. Mount flat on cardboard.
Board: 3×2 markers, 5 cm each, 1.2 cm gap, DICT_6X6_250.

---

## Reproduce the Experiments

```bash
# Quick (n=15, ~2 min)
bash run_all_conditions.sh

# Full paper quality (n=100, ~14 min)
# Edit run_one_condition.py: N_TRIALS = 15 → N_TRIALS = 100
bash run_all_conditions.sh
```

Results saved to `experiments_v3/results/`.

---

## Occlusion Results
![Occlusion Study](figures/fig3_occlusion_v3.png)

---

## Blur Results
![Blur Study](figures/fig2_blur_v3.png)

---

## Citation

```bibtex
@article{medisetti2025mcawpf,
  title={{MC-AWPF}: Multi-Camera Adaptive Weighted Pose Fusion
         for Robust 6-DoF {ArUco} Board Estimation},
  author={Medisetti, Renukeswar},
  journal={arXiv preprint},
  year={2025}
}
```

---

## Contact

**Medisetti Renukeswar** — medisettirenukeswar83@gmail.com
## Publication

📄 Paper: MC-AWPF: Multi-Camera Adaptive Weighted Pose Fusion for Robust 6-DoF ArUco Board Estimation  
DOI: https://doi.org/10.13140/RG.2.2.14788.80000
LinkedIn: [linkedin.com/in/renukeswar-medisetti-rk](https://www.linkedin.com/in/renukeswar-medisetti-rk/)
