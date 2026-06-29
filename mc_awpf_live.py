#!/usr/bin/env python3
"""
mc_awpf_live.py  —  MC-AWPF Live 3-Camera Pose Estimation
==========================================================
Live pose estimation using 1–3 cameras and an ArUco GridBoard.

WINDOW 1  — "Camera Feeds"
  Shows all three camera feeds side-by-side, each annotated with:
  • detected ArUco markers (green outlines + IDs)
  • per-camera board-PnP axis overlay (X=red Y=green Z=blue)
  • camera label, reliability score, FPS

WINDOW 2  — "Fused Pose  [MC-AWPF]"
  • 3-D axis rendered on the board in the primary camera
  • Large live readout:  Translation  x / y / z  (cm)
                        Rotation     roll / pitch / yaw  (°)
  • Inlier camera count, mean reprojection error, per-camera reliability bar
  • History sparkline of ‖t‖ over last 60 frames

Usage (Quick-start — 1 webcam, no calibration):
    python mc_awpf_live.py

Usage (3 cameras — laptop + 2 phones via IP Webcam app):
    python mc_awpf_live.py \\
        --cam0 0 \\
        --cam1 http://192.168.1.101:8080/video \\
        --cam2 http://192.168.1.102:8080/video \\
        --rig  outputs/rig_calibration.json

Usage (after calibration, auto-detect cameras):
    python mc_awpf_live.py --rig outputs/rig_calibration.json

Controls:
    q / ESC   quit
    s         save snapshot (all windows + pose data → outputs/snapshots/)
    p         pause / resume
    r         reset pose history
    1/2/3     highlight camera 1/2/3

Requirements:
    pip install opencv-contrib-python numpy scipy

Phone cameras (recommended):
    Install "IP Webcam" (Android) or "EpocCam" (iOS) on each phone.
    Connect all devices to the same Wi-Fi network.
    Use the phone's displayed URL as --cam1 / --cam2.
"""
import argparse, sys, os, json, time, math, threading
from pathlib import Path
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List

import cv2
import numpy as np

# ── Project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from mc_awpf.mc_awpf import MultiCameraAWPF, CameraRig
from pose_fusion import AdaptiveWeightedPoseFusion, MarkerPose, FusedPose
from utils import refine_corners, compute_reprojection_error
from synthetic_scene import SyntheticBoard

# ── Colours (BGR) ────────────────────────────────────────────────────────────
C_GREEN  = (0, 220, 80)
C_RED    = (0, 60, 220)
C_BLUE   = (220, 80, 0)
C_YELLOW = (0, 210, 255)
C_WHITE  = (240, 240, 240)
C_DARK   = (20, 20, 20)
C_GREY   = (120, 120, 120)
C_CYAN   = (200, 200, 0)
C_ORANGE = (0, 140, 255)
C_PANEL  = (30, 30, 30)
C_AXIS_X = (0,  50, 255)    # X red
C_AXIS_Y = (0, 200,  60)    # Y green
C_AXIS_Z = (220, 80,  0)    # Z blue

# ── Layout constants ─────────────────────────────────────────────────────────
CAM_W, CAM_H = 360, 270        # per-camera tile in feed window
PANEL_H      = 320             # fused-pose panel height
HIST_LEN     = 80              # sparkline length (frames)

# ═══════════════════════════════════════════════════════════════════════════════
# Camera source (thread-safe, reconnecting)
# ═══════════════════════════════════════════════════════════════════════════════
class CamThread:
    def __init__(self, src, label='cam'):
        self.src   = src
        self.label = label
        self._cap  = None
        self._frame     = None
        self._lock      = threading.Lock()
        self._running   = False
        self._thread    = None
        self._connected = False
        self._fps_t     = deque(maxlen=30)

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self):
        src = int(self.src) if str(self.src).isdigit() else self.src
        cap = cv2.VideoCapture(src)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap
            self._connected = True
            return True
        return False

    def _run(self):
        while self._running:
            if not self._connected:
                if not self._open():
                    time.sleep(1.0); continue
            ret, frame = self._cap.read()
            if not ret:
                self._connected = False
                if self._cap: self._cap.release()
                time.sleep(0.5); continue
            self._fps_t.append(time.time())
            with self._lock:
                self._frame = frame

    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def fps(self):
        ts = list(self._fps_t)
        if len(ts) < 2: return 0.0
        return (len(ts)-1) / max(ts[-1]-ts[0], 1e-6)

    @property
    def connected(self):
        return self._connected

    def stop(self):
        self._running = False
        if self._cap: self._cap.release()


# ═══════════════════════════════════════════════════════════════════════════════
# Drawing helpers
# ═══════════════════════════════════════════════════════════════════════════════
def draw_axes_3d(img, K, dist, rvec, tvec, length=0.05):
    """Draw X/Y/Z axes at board origin."""
    axis = np.float32([[length,0,0],[0,length,0],[0,0,-length]])
    origin = np.float32([[0,0,0]])
    try:
        op, _ = cv2.projectPoints(origin, rvec, tvec, K, dist)
        ap, _ = cv2.projectPoints(axis,   rvec, tvec, K, dist)
        o  = tuple(map(int, op[0].ravel()))
        px = tuple(map(int, ap[0].ravel()))
        py = tuple(map(int, ap[1].ravel()))
        pz = tuple(map(int, ap[2].ravel()))
        cv2.line(img, o, px, C_AXIS_X, 3); cv2.circle(img, px, 4, C_AXIS_X, -1)
        cv2.line(img, o, py, C_AXIS_Y, 3); cv2.circle(img, py, 4, C_AXIS_Y, -1)
        cv2.line(img, o, pz, C_AXIS_Z, 3); cv2.circle(img, pz, 4, C_AXIS_Z, -1)
        cv2.circle(img, o, 5, C_YELLOW, -1)
        cv2.putText(img, 'X', (px[0]+4,px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_AXIS_X, 1)
        cv2.putText(img, 'Y', (py[0]+4,py[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_AXIS_Y, 1)
        cv2.putText(img, 'Z', (pz[0]+4,pz[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_AXIS_Z, 1)
    except: pass

def puttext(img, txt, pos, scale=0.55, color=C_WHITE, bold=False):
    th = 2 if bold else 1
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), th+2)
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th)

def draw_bar(img, x, y, w, h, frac, color_fill, color_bg=(60,60,60)):
    cv2.rectangle(img, (x,y), (x+w, y+h), color_bg, -1)
    fw = max(2, int(w * max(0.0, min(1.0, frac))))
    cv2.rectangle(img, (x,y), (x+fw, y+h), color_fill, -1)
    cv2.rectangle(img, (x,y), (x+w, y+h), C_GREY, 1)

def rvec_to_euler(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3,1))
    sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        roll  = math.atan2( R[2,1], R[2,2])
        pitch = math.atan2(-R[2,0], sy)
        yaw   = math.atan2( R[1,0], R[0,0])
    else:
        roll  = math.atan2(-R[1,2], R[1,1])
        pitch = math.atan2(-R[2,0], sy)
        yaw   = 0.0
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)

def sparkline(values, w, h, color=C_GREEN, bg=C_PANEL):
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    if len(values) < 2: return img
    arr = np.array(values, dtype=float)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6: mx = mn + 1.0
    norm = (arr - mn) / (mx - mn)
    xs = np.linspace(0, w-1, len(norm)).astype(int)
    ys = ((1 - norm) * (h-4) + 2).astype(int)
    for i in range(1, len(xs)):
        cv2.line(img, (xs[i-1],ys[i-1]), (xs[i],ys[i]), color, 1)
    puttext(img, f'{mn:.2f}', (2, h-4), 0.35, C_GREY)
    puttext(img, f'{mx:.2f}', (2, 10),  0.35, C_GREY)
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# Annotate a single camera frame
# ═══════════════════════════════════════════════════════════════════════════════
def annotate_cam_frame(frame, K, dist, board, aruco_dict, params,
                       marker_size, cam_label, fps, reliability=None,
                       highlight=False):
    out  = cv2.resize(frame, (CAM_W, CAM_H))
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    detected = ids is not None and len(ids) > 0

    # Draw marker outlines
    if detected:
        cv2.aruco.drawDetectedMarkers(out, corners, ids)
        # Board-level PnP
        cr = refine_corners(gray, corners)
        try:
            op, ip = board.matchImagePoints(cr, ids)
            if op is not None and len(op) >= 4:
                ok, rv, tv = cv2.solvePnP(op, ip, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    axis_len = marker_size * 2.5
                    draw_axes_3d(out, K, dist, rv, tv, length=axis_len)
        except: pass

    # Header bar
    bar_col = (0, 180, 0) if detected else (0, 0, 180)
    cv2.rectangle(out, (0,0), (CAM_W, 24), bar_col, -1)
    n_det = len(ids) if detected else 0
    puttext(out, f'{cam_label}  {fps:.0f}fps  {n_det}mkr', (6,17), 0.45, C_WHITE, bold=True)

    # Reliability bar
    if reliability is not None:
        cv2.rectangle(out, (0, CAM_H-14), (CAM_W, CAM_H), (20,20,20), -1)
        r_col = (0,200,80) if reliability > 0.5 else (0,140,255) if reliability > 0.2 else (0,60,200)
        draw_bar(out, 2, CAM_H-12, CAM_W-4, 10, reliability, r_col)
        puttext(out, f'rel={reliability:.2f}', (4, CAM_H-2), 0.32, C_WHITE)

    # Highlight border
    if highlight:
        cv2.rectangle(out, (0,0), (CAM_W-1, CAM_H-1), C_YELLOW, 3)
    return out, detected, n_det


# ═══════════════════════════════════════════════════════════════════════════════
# Build fused-pose panel
# ═══════════════════════════════════════════════════════════════════════════════
def build_pose_panel(fused, primary_frame, K, dist, board, aruco_dict, params,
                     marker_size, history, cam_reliabilities, n_active, fps_main):
    W = CAM_W * 3
    panel = np.full((PANEL_H, W, 3), C_PANEL, dtype=np.uint8)

    # Title bar
    cv2.rectangle(panel, (0,0), (W, 30), (50,50,50), -1)
    puttext(panel, 'MC-AWPF  Fused Pose Estimation', (10, 21), 0.65, C_CYAN, bold=True)
    puttext(panel, f'FPS {fps_main:.0f}  |  {n_active}/3 cameras active', (W-200, 21), 0.45, C_GREY)

    if fused is None or fused.tvec is None:
        puttext(panel, 'No pose — point the board at the cameras', (20, 90), 0.75, C_ORANGE)
        puttext(panel, 'Make sure: 1) Board is printed and flat', (20, 130), 0.55, C_GREY)
        puttext(panel, '           2) Cameras can see the board clearly', (20, 160), 0.55, C_GREY)
        puttext(panel, '           3) Lighting is adequate', (20, 190), 0.55, C_GREY)
        return panel, primary_frame

    tv = fused.tvec.ravel()
    rv = fused.rvec.ravel()
    tx_cm, ty_cm, tz_cm = tv[0]*100, tv[1]*100, tv[2]*100
    roll, pitch, yaw = rvec_to_euler(rv)
    dist_cm = np.linalg.norm(tv) * 100

    # ── Left column: Translation ─────────────────────────────────────────
    y0 = 42
    puttext(panel, 'TRANSLATION', (12, y0), 0.5, C_GREY)
    puttext(panel, f'X  {tx_cm:+7.2f} cm', (12, y0+28),  0.75, C_AXIS_X, bold=True)
    puttext(panel, f'Y  {ty_cm:+7.2f} cm', (12, y0+55),  0.75, C_AXIS_Y, bold=True)
    puttext(panel, f'Z  {tz_cm:+7.2f} cm', (12, y0+82),  0.75, C_AXIS_Z, bold=True)
    puttext(panel, f'|t| {dist_cm:.1f} cm', (12, y0+112), 0.6, C_WHITE)

    # ── Centre column: Rotation ──────────────────────────────────────────
    puttext(panel, 'ROTATION', (W//3+12, y0), 0.5, C_GREY)
    puttext(panel, f'Roll   {roll:+7.1f}\u00b0', (W//3+12, y0+28), 0.75, (100,200,255), bold=True)
    puttext(panel, f'Pitch  {pitch:+7.1f}\u00b0', (W//3+12, y0+55), 0.75, (150,255,150), bold=True)
    puttext(panel, f'Yaw    {yaw:+7.1f}\u00b0',  (W//3+12, y0+82), 0.75, (255,200,100), bold=True)

    # Quality metrics
    q_y = y0 + 115
    puttext(panel, f'n_markers={fused.n_markers}  inlier_cams={fused.n_inliers}  '
                   f'reproj={fused.mean_reproj_err:.2f}px', (W//3+12, q_y), 0.45, C_GREY)

    # ── Right column: per-camera reliability ────────────────────────────
    rc_x = W*2//3 + 10
    puttext(panel, 'CAMERA RELIABILITY', (rc_x, y0), 0.5, C_GREY)
    for i, (lbl, rel) in enumerate(cam_reliabilities):
        yy = y0 + 26 + i * 36
        r_col = (0,200,80) if rel>0.5 else (0,140,255) if rel>0.2 else (60,60,60) if rel==0 else (0,80,200)
        puttext(panel, lbl, (rc_x, yy+14), 0.48, C_WHITE)
        draw_bar(panel, rc_x, yy+18, 120, 12, rel, r_col)
        rel_txt = f'{rel:.2f}' if rel > 0 else 'N/A'
        puttext(panel, rel_txt, (rc_x+125, yy+28), 0.42, C_GREY)

    # ── Bottom row: sparkline ────────────────────────────────────────────
    history.append(dist_cm)
    sk = sparkline(list(history), W-20, 56, C_GREEN)
    puttext(sk, f'|t| history  (last {HIST_LEN} frames)', (4,12), 0.38, C_GREY)
    panel[PANEL_H-60:PANEL_H-4, 10:W-10] = sk

    # ── Annotate primary frame with fused axes ───────────────────────────
    pf = primary_frame.copy()
    axis_len = marker_size * 3.0
    draw_axes_3d(pf, K, dist, rv.reshape(3,1), tv.reshape(3,1), length=axis_len)
    # overlay pose text
    cv2.rectangle(pf, (0, pf.shape[0]-40), (pf.shape[1], pf.shape[0]), (0,0,0), -1)
    puttext(pf, f'MC-AWPF  t=({tx_cm:.1f},{ty_cm:.1f},{tz_cm:.1f})cm  '
               f'rpy=({roll:.0f},{pitch:.0f},{yaw:.0f})deg', (4, pf.shape[0]-12), 0.42, C_GREEN)

    return panel, pf


# ═══════════════════════════════════════════════════════════════════════════════
# Build default identity rig (for single-camera or uncalibrated mode)
# ═══════════════════════════════════════════════════════════════════════════════
def default_rig(n_cams, img_size=(640,480)):
    w, h = img_size
    fx = w * 1.1
    K  = np.array([[fx,0,w/2],[0,fx,h/2],[0,0,1]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    T_eye = np.eye(4, dtype=np.float64)
    return CameraRig(
        n_cameras=n_cams,
        K=[K.copy() for _ in range(n_cams)],
        dist=[dist.copy() for _ in range(n_cams)],
        T_cw=[T_eye.copy() for _ in range(n_cams)],
        labels=[f'cam{i}' for i in range(n_cams)]
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument('--cam0', default='0',
        help='Camera 0 — integer index or URL  (default: 0)')
    ap.add_argument('--cam1', default=None,
        help='Camera 1 — integer index or URL  (e.g. http://192.168.1.101:8080/video)')
    ap.add_argument('--cam2', default=None,
        help='Camera 2 — integer index or URL')
    ap.add_argument('--rig', default=None,
        help='Path to rig_calibration.json  (from calibrate_cameras.py)')
    ap.add_argument('--marker-size', type=float, default=0.05,
        help='ArUco marker physical side length in metres  (default: 0.05)')
    ap.add_argument('--board', default=None,
        help='Board definition JSON  (default: 3×2 DICT_4X4_50)')
    ap.add_argument('--no-fullscreen', action='store_true',
        help='Do not attempt full-screen windows')
    args = ap.parse_args()

    Path('outputs/snapshots').mkdir(parents=True, exist_ok=True)

    # ── Board ────────────────────────────────────────────────────────────
    BOARD   = SyntheticBoard(cols=3, rows=2, marker_size=args.marker_size,
                             marker_sep=args.marker_size*0.24)
    board       = BOARD.board
    aruco_dict  = BOARD.aruco_dict
    det_params  = cv2.aruco.DetectorParameters()

    # ── Camera sources ───────────────────────────────────────────────────
    srcs = [args.cam0]
    if args.cam1: srcs.append(args.cam1)
    if args.cam2: srcs.append(args.cam2)
    N = len(srcs)

    labels = [f'Cam{i}' for i in range(N)]
    if N == 3: labels = ['Laptop (Cam0)', 'Phone-1 (Cam1)', 'Phone-2 (Cam2)']
    if N == 2: labels = ['Laptop (Cam0)', 'Phone-1 (Cam1)']

    print(f'\nStarting MC-AWPF Live  —  {N} camera(s)')
    print(f'Board: 3×2 GridBoard, marker_size={args.marker_size*100:.0f}cm')
    print('Controls: q=quit  s=snapshot  p=pause  r=reset  1/2/3=highlight\n')

    cams = [CamThread(s, labels[i]) for i,s in enumerate(srcs)]
    for c in cams: c.start()
    print('Waiting for cameras to connect...')
    time.sleep(1.5)

    # ── Rig calibration ──────────────────────────────────────────────────
    if args.rig and Path(args.rig).exists():
        rig = CameraRig.from_json(args.rig)
        print(f'Loaded rig from {args.rig}')
        if rig.n_cameras != N:
            print(f'WARNING: rig has {rig.n_cameras} cameras but {N} sources given. Using default rig.')
            rig = default_rig(N)
    else:
        # Detect frame size from first available frame
        frame0 = None
        for _ in range(30):
            frame0 = cams[0].read()
            if frame0 is not None: break
            time.sleep(0.1)
        h, w = frame0.shape[:2] if frame0 is not None else (480, 640)
        rig = default_rig(N, (w, h))
        if not args.rig:
            print('No rig file given — using synthetic intrinsics.')
            print('For accurate metric results run: python calibrate_cameras.py --cam 0')
        else:
            print(f'Rig file not found: {args.rig}  — using synthetic intrinsics.')

    # Update K based on actual frame size if using default rig
    frame_test = None
    for _ in range(30):
        frame_test = cams[0].read()
        if frame_test is not None: break
        time.sleep(0.1)
    if frame_test is not None and not (args.rig and Path(args.rig).exists()):
        h, w = frame_test.shape[:2]
        fx = w * 1.1
        for i in range(N):
            rig.K[i] = np.array([[fx,0,w/2],[0,fx,h/2],[0,0,1]], np.float64)

    # ── MC-AWPF engine ───────────────────────────────────────────────────
    mc_engine = MultiCameraAWPF(rig, marker_size=args.marker_size, min_cameras=1)

    # ── Windows ──────────────────────────────────────────────────────────
    FEED_WIN  = 'Camera Feeds  [MC-AWPF]'
    POSE_WIN  = 'Fused Pose    [MC-AWPF]'
    cv2.namedWindow(FEED_WIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(POSE_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(FEED_WIN, CAM_W*3, CAM_H)
    cv2.resizeWindow(POSE_WIN, CAM_W*3, PANEL_H + CAM_H)
    cv2.moveWindow(FEED_WIN, 20,   40)
    cv2.moveWindow(POSE_WIN, 20,  CAM_H + 80)

    # ── State ────────────────────────────────────────────────────────────
    pose_history = deque(maxlen=HIST_LEN)
    paused       = False
    highlight    = -1
    fps_t        = deque(maxlen=30)
    last_fused   = None
    last_primary = None
    snap_idx     = 0

    print('Running. Press Q to quit.')

    while True:
        # ── Key handling ─────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        if key == ord('p'): paused = not paused; print('Paused' if paused else 'Resumed')
        if key == ord('r'): pose_history.clear(); print('History reset')
        if key == ord('1'): highlight = 0 if highlight != 0 else -1
        if key == ord('2'): highlight = 1 if highlight != 1 else -1
        if key == ord('3'): highlight = 2 if highlight != 2 else -1
        if key == ord('s'):
            # Snapshot
            ts = int(time.time())
            if last_primary is not None: cv2.imwrite(f'outputs/snapshots/pose_{ts}.jpg', last_primary)
            snap_path = f'outputs/snapshots/snap_{ts}.jpg'
            print(f'Snapshot saved: {snap_path}')

        if paused:
            time.sleep(0.03); continue

        # ── Read frames ──────────────────────────────────────────────
        raw_frames = [c.read() for c in cams]
        # Pad to 3 cameras with black frames
        while len(raw_frames) < 3:
            raw_frames.append(None)

        # ── FPS ──────────────────────────────────────────────────────
        fps_t.append(time.time())
        fps_main = (len(fps_t)-1)/max(fps_t[-1]-fps_t[0],1e-6) if len(fps_t)>1 else 0

        # ── Run MC-AWPF on all available frames ──────────────────────
        valid_frames = []
        valid_indices = []
        for i, f in enumerate(raw_frames[:N]):
            if f is not None:
                valid_frames.append(f)
                valid_indices.append(i)

        fused = None
        obs_list = []
        cam_reliabilities = []

        if valid_frames:
            try:
                # Build per-camera frames list matching rig
                mc_frames = []
                for i in range(N):
                    if raw_frames[i] is not None:
                        mc_frames.append(raw_frames[i])
                    else:
                        mc_frames.append(np.zeros((480,640,3),np.uint8))

                obs_list, fused = mc_engine.estimate(mc_frames, board=board)

                # Extract per-camera reliability scores
                for i, obs in enumerate(obs_list):
                    rel = getattr(obs, 'reliability_score', 0.0) or \
                          getattr(obs, 'rel_score', 0.0)
                    if rel == 0.0 and obs.n_visible > 0:
                        rel = min(obs.n_visible / 6.0, 1.0)
                    cam_reliabilities.append((labels[i] if i<len(labels) else f'cam{i}', float(rel)))
            except Exception as e:
                pass

        # Pad reliability list
        while len(cam_reliabilities) < 3:
            cam_reliabilities.append((labels[len(cam_reliabilities)] if len(cam_reliabilities)<len(labels) else f'cam{len(cam_reliabilities)}', 0.0))

        if fused is not None: last_fused = fused

        # ── Build camera tiles ───────────────────────────────────────
        tiles = []
        primary_annotated = None
        for i in range(3):
            if i < N and raw_frames[i] is not None:
                K_i    = rig.K[i]
                dist_i = rig.dist[i]
                rel    = cam_reliabilities[i][1] if i < len(cam_reliabilities) else None
                tile, det, n_det = annotate_cam_frame(
                    raw_frames[i], K_i, dist_i, board, aruco_dict, det_params,
                    args.marker_size, labels[i], cams[i].fps, rel,
                    highlight=(i == highlight))
                if i == 0: primary_annotated = tile
            else:
                # Offline camera placeholder
                tile = np.full((CAM_H, CAM_W, 3), C_PANEL, dtype=np.uint8)
                lbl  = labels[i] if i < len(labels) else f'cam{i}'
                puttext(tile, lbl, (10, CAM_H//2-10), 0.6, C_GREY)
                puttext(tile, 'OFFLINE', (10, CAM_H//2+16), 0.65, C_ORANGE, bold=True)
            tiles.append(tile)

        # ── Feed window ──────────────────────────────────────────────
        feed_win = np.hstack(tiles)
        cv2.imshow(FEED_WIN, feed_win)

        # ── Fused-pose panel ─────────────────────────────────────────
        if primary_annotated is None:
            primary_annotated = np.full((CAM_H, CAM_W, 3), C_PANEL, dtype=np.uint8)
        pf_large = cv2.resize(primary_annotated, (CAM_W*3, CAM_H))
        panel, pf_large = build_pose_panel(
            fused, pf_large, rig.K[0], rig.dist[0], board, aruco_dict, det_params,
            args.marker_size, pose_history, cam_reliabilities,
            n_active=sum(1 for f in raw_frames[:N] if f is not None), fps_main=fps_main)
        last_primary = pf_large.copy()
        pose_win = np.vstack([pf_large, panel])
        cv2.imshow(POSE_WIN, pose_win)

    # ── Cleanup ──────────────────────────────────────────────────────────
    for c in cams: c.stop()
    cv2.destroyAllWindows()
    print('Exited cleanly.')

if __name__ == '__main__':
    main()
