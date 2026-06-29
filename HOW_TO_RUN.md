# MC-AWPF — How to Run: Complete Step-by-Step Guide
## From ZIP to Live Results in VS Code

---

## STEP 0 — One-time Setup

### 0.1 Unzip and open in VS Code

```
MC_AWPF_Complete_Project/
├── mc_awpf_live.py          ← LIVE demo (3 cameras + fused pose window)
├── calibrate_cameras.py     ← Calibrate each camera
├── generate_aruco_board.py  ← Print your ArUco board
├── mc_awpf/                 ← Core algorithm
├── outputs/                 ← All outputs go here
└── requirements.txt
```

Open VS Code, then: **File → Open Folder → select MC_AWPF_Complete_Project**

### 0.2 Open a terminal in VS Code
Menu: **Terminal → New Terminal**

### 0.3 Install dependencies (once only)
```bash
pip install opencv-contrib-python numpy scipy matplotlib
```

---

## STEP 1 — Print the ArUco Board

Run once to generate the board image:
```bash
python generate_aruco_board.py
```
Output: `outputs/board/aruco_gridboard_300dpi.png`

**Print it:**
- Open `outputs/board/aruco_gridboard_300dpi.png`
- Print at 100% scale on A4 paper (do not fit-to-page)
- Stick it flat on a rigid piece of cardboard or foam board
- The board is ~20cm × 13cm (3×2 markers, each 5cm, 1.2cm gap)

---

## STEP 2 — Quick Start (1 camera, no calibration)

Just to see if everything works — point your laptop webcam at the board:
```bash
python mc_awpf_live.py
```

You will see **two windows open immediately:**

**Window 1 — "Camera Feeds [MC-AWPF]"**
- Shows your webcam feed
- Green outlines appear around detected markers
- X/Y/Z axes drawn on the board (red/green/blue)

**Window 2 — "Fused Pose [MC-AWPF]"**
- Large readout of X, Y, Z translation in cm
- Roll, Pitch, Yaw in degrees
- History graph of distance over time
- **Move the board — the numbers update live**

**Controls while running:**
| Key | Action |
|-----|--------|
| `q` or `ESC` | Quit |
| `s` | Save snapshot to `outputs/snapshots/` |
| `p` | Pause / resume |
| `r` | Reset history graph |
| `1` `2` `3` | Highlight camera 1 / 2 / 3 |

---

## STEP 3 — Add Phone Cameras (2 more cameras)

### 3.1 Install IP Webcam app on each phone

**Android:** Install **"IP Webcam"** (by Pavel Khlebovich) — free on Play Store
**iOS:** Install **"EpocCam"** or **"DroidCam"**

### 3.2 Start the app on each phone
- Open IP Webcam → tap **"Start server"** at the bottom
- Note the URL shown (e.g. `http://192.168.1.101:8080/video`)
- Both phones and laptop **must be on the same Wi-Fi network**

### 3.3 Run with 3 cameras (before calibration)
```bash
python mc_awpf_live.py \
    --cam0 0 \
    --cam1 http://192.168.1.101:8080/video \
    --cam2 http://192.168.1.102:8080/video
```
Replace the IPs with what your phones show.

You will now see **all three camera feeds** in Window 1, and the **fused pose** 
from all three cameras in Window 2.

---

## STEP 4 — Calibrate the Cameras (for accurate metric results)

> **Skip this step for qualitative testing.** Do this for the research results.

You need to print a **checkerboard** (9×7 inner corners, 25mm squares).
Download from: https://calib.io/pages/camera-calibration-pattern-generator
Print at 100% scale.

### 4.1 Calibrate each camera
```bash
# Laptop webcam
python calibrate_cameras.py --cam 0

# Phone 1 (IP camera)  
python calibrate_cameras.py --cam 1 --url http://192.168.1.101:8080/video

# Phone 2
python calibrate_cameras.py --cam 2 --url http://192.168.1.102:8080/video
```

**During calibration:**
- Hold the checkerboard at different angles/distances
- Press `SPACE` to capture (aim for 20+ captures)
- Keep reprojection error < 0.5px
- Press `q` when done

Output: `outputs/cam0_intrinsics.npz`, `outputs/cam1_intrinsics.npz`, `outputs/cam2_intrinsics.npz`

### 4.2 Calibrate camera positions (extrinsics)
All 3 cameras must see the ArUco board **at the same time**:
```bash
python calibrate_cameras.py --extrinsics \
    --cam0-npz outputs/cam0_intrinsics.npz \
    --cam1-npz outputs/cam1_intrinsics.npz \
    --cam2-npz outputs/cam2_intrinsics.npz \
    --url1 http://192.168.1.101:8080/video \
    --url2 http://192.168.1.102:8080/video \
    --out  outputs/rig_calibration.json
```

Press `SPACE` to capture 15+ frames with the board visible to all cameras.

Output: `outputs/rig_calibration.json`

### 4.3 Run live with calibration
```bash
python mc_awpf_live.py \
    --cam0 0 \
    --cam1 http://192.168.1.101:8080/video \
    --cam2 http://192.168.1.102:8080/video \
    --rig  outputs/rig_calibration.json
```

---

## STEP 5 — Run Expanded Monte Carlo Experiments (n=100)

This runs all 34 experimental conditions with n=100 trials each (~14 min):

```bash
# Edit the trial count first:
# Open run_one_condition.py in VS Code, change N_TRIALS = 15 → N_TRIALS = 100

# Then run all conditions:
bash run_all_conditions.sh
```

Or run individual experiments:
```bash
python run_one_condition.py v3_noise_study "noise=0"  '{"label":"noise=0","noise_std":0}'
python run_one_condition.py v3_noise_study "noise=10" '{"label":"noise=10","noise_std":10}'
# ... etc (see run_all_conditions.sh for the full list)
```

Results saved to: `experiments_v3/results/`

---

## STEP 6 — Collect Real-World Data for the Paper

### 6.1 Capture synchronized frames

With your 3 cameras running, capture frames for each experiment:
```bash
# Baseline experiment (30 frames, board stationary at ~50cm)
python reproducibility/real_world/capture_images.py \
    --experiment expA_baseline \
    --cameras 0 1 2 \
    --n-frames 30

# Occlusion experiment (cover 2 markers with white paper)
python reproducibility/real_world/capture_images.py \
    --experiment expD_occlusion_2markers \
    --cameras 0 1 2 \
    --n-frames 15
```

Press `SPACE` to capture, `q` to quit.

### 6.2 Evaluate captured data
```bash
python reproducibility/real_world/evaluate_real_data.py \
    --rig  outputs/rig_calibration.json \
    --data real_world_data/raw/ \
    --output real_world_data/results/
```

Output: `real_world_data/results/real_world_results.csv`

---

## STEP 7 — Generate Final Paper Figures

After experiments are done:
```bash
python generate_figures_v2.py
```

Figures saved to: `figures_v2/`

---

## Quick Reference

| Task | Command |
|------|---------|
| Quick demo (1 cam) | `python mc_awpf_live.py` |
| 3-camera live | `python mc_awpf_live.py --cam0 0 --cam1 URL1 --cam2 URL2` |
| With calibration | `python mc_awpf_live.py --rig outputs/rig_calibration.json ...` |
| Calibrate camera | `python calibrate_cameras.py --cam 0` |
| Print board | `python generate_aruco_board.py` |
| Run n=100 experiments | Edit N_TRIALS=100 in run_one_condition.py, then `bash run_all_conditions.sh` |
| Capture real data | `python reproducibility/real_world/capture_images.py --experiment NAME` |
| Evaluate real data | `python reproducibility/real_world/evaluate_real_data.py --rig ... --data ...` |

---

## Troubleshooting

**"No module named cv2"**
```bash
pip install opencv-contrib-python
```

**"No pose — point the board at the cameras"**
- Board must be printed (not on-screen, as it glares)
- Ensure good lighting — not too dark, not backlit
- Move 30–80cm from camera
- Make sure `generate_aruco_board.py` was run and board was printed

**Phone camera not connecting**
- Both phone and laptop must be on the same Wi-Fi
- Disable phone firewall/data saver
- Try `http://PHONE_IP:8080/video` in a browser first to confirm it works

**Pose is wrong scale (cm values don't match real measurement)**
- Calibrate the cameras (Step 4) for metric accuracy
- OR set `--marker-size` to match your printed marker's actual side length in metres

**Windows not appearing**
- Make sure a display is connected
- On headless systems add `export DISPLAY=:0` before running
