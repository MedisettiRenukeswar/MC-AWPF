"""
calibrate_cameras.py
====================
Interactive calibration wizard for the 3-camera cube-pose rig.

Calibrates:
  cam0  — laptop webcam (index 0)
  cam1  — phone 1 IP camera
  cam2  — phone 2 IP camera

Uses a printed checkerboard (default 9×6 inner corners, 2.5 cm squares).

Usage
-----
Step 1 — calibrate each camera individually:

    python calibrate_cameras.py --cam 0
    python calibrate_cameras.py --cam 1 --url http://192.168.1.101:8080/video
    python calibrate_cameras.py --cam 2 --url http://192.168.1.102:8080/video

Step 2 — estimate extrinsics from a shared ArUco board view:

    python calibrate_cameras.py --extrinsics \
        --cam0-npz outputs/cam0_intrinsics.npz \
        --cam1-npz outputs/cam1_intrinsics.npz \
        --cam2-npz outputs/cam2_intrinsics.npz \
        --url1 http://192.168.1.101:8080/video \
        --url2 http://192.168.1.102:8080/video \
        --out  outputs/rig_calibration.json

Controls during capture:
    SPACE   capture a frame
    d       delete last frame
    c       run calibration with frames so far
    q / ESC quit
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from camera_sources import CameraSource, CameraRigSources
from cube_board import CubeBoard


# ---------------------------------------------------------------------------
# Checkerboard intrinsic calibration
# ---------------------------------------------------------------------------

def calibrate_intrinsics(source_arg: str,
                          rows: int = 6,
                          cols: int = 9,
                          square_cm: float = 2.5,
                          out_path: str = "outputs/cam_intrinsics.npz",
                          n_target: int = 20) -> dict:
    """Capture frames interactively and compute intrinsics.

    Parameters
    ----------
    source_arg : Device index (e.g. '0') or URL string.
    rows, cols : Inner corner count of the checkerboard.
    square_cm  : Physical square size in centimetres.
    out_path   : Where to save the .npz result.
    n_target   : Number of good frames to collect before auto-calibrating.
    """
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    src = int(source_arg) if source_arg.isdigit() else source_arg
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: {source_arg}")

    pattern   = (cols, rows)
    sq        = square_cm / 100.0        # metres
    criteria  = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

    obj_pts = []
    img_pts = []
    img_size = None

    print(f"\n{'='*60}")
    print(f"Intrinsic calibration — source: {source_arg}")
    print(f"Checkerboard: {cols}×{rows} inner corners, {square_cm} cm squares")
    print(f"Target: {n_target} good frames")
    print("Controls:  SPACE=capture  d=delete last  c=calibrate  q=quit")
    print(f"{'='*60}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream lost.")
            break

        gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])

        # Preview corner detection
        ret_cb, corners = cv2.findChessboardCorners(gray, pattern, None)
        disp = frame.copy()

        if ret_cb:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(disp, pattern, corners2, ret_cb)
            status = "Board detected — press SPACE to capture"
            color  = (0, 200, 0)
        else:
            status = "Board NOT detected"
            color  = (0, 0, 200)

        cv2.putText(disp, f"Frames: {len(obj_pts)}/{n_target}  {status}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.imshow(f"Calibration — {source_arg}  (q=quit)", disp)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord(' ') and ret_cb:
            obj_pts.append(objp)
            img_pts.append(corners2)
            print(f"  Captured frame {len(obj_pts)}")
            if len(obj_pts) >= n_target:
                print(f"\n  {n_target} frames collected — calibrating …")
                break
        elif key == ord('d') and obj_pts:
            obj_pts.pop(); img_pts.pop()
            print(f"  Deleted last frame  ({len(obj_pts)} remaining)")
        elif key == ord('c') and len(obj_pts) >= 4:
            print(f"\n  Calibrating from {len(obj_pts)} frames …")
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(obj_pts) < 4:
        print("Not enough frames for calibration (need ≥ 4).")
        return {}

    print(f"Calibrating from {len(obj_pts)} frames …")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, img_size, None, None
    )
    print(f"  RMS reprojection error: {rms:.4f} px")
    print(f"  fx={K[0,0]:.1f}  fy={K[1,1]:.1f}  "
          f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")

    np.savez(out_path, K=K, dist=dist, reproj_err=rms,
             frame_width=img_size[0], frame_height=img_size[1])
    print(f"  Saved: {out_path}")

    return {"K": K, "dist": dist, "reproj_err": rms}


# ---------------------------------------------------------------------------
# Extrinsic calibration (shared ArUco board view)
# ---------------------------------------------------------------------------

def calibrate_extrinsics(cam_npz: list,
                          cam_sources: list,
                          out_json: str = "outputs/rig_calibration.json",
                          cube_side_m: float = 0.06,
                          n_frames: int = 30):
    """Estimate camera-to-camera extrinsics using a shared ArUco board.

    Simultaneously captures from all cameras, detects the cube board,
    and computes relative poses using camera 0 as the world reference.

    Parameters
    ----------
    cam_npz    : List of .npz paths, one per camera.
    cam_sources: List of source strings ('0', URL, …).
    out_json   : Output rig calibration JSON path.
    cube_side_m: Cube side in metres (used to define board geometry).
    n_frames   : Number of frames to average extrinsics over.
    """
    from mc_awpf.mc_awpf import CameraRig

    print(f"\n{'='*60}")
    print("Extrinsic calibration")
    print(f"Cameras: {len(cam_sources)}  target frames: {n_frames}")
    print("Hold the cube so all cameras see at least one face.")
    print("Controls:  SPACE=capture  q=quit")
    print(f"{'='*60}\n")

    # Load intrinsics
    Ks = []; dists = []
    for p in cam_npz:
        data = np.load(p)
        Ks.append(data['K'].astype(np.float64))
        dists.append(data['dist'].astype(np.float64))

    cube = CubeBoard(cube_side_m=cube_side_m)

    # Open cameras
    caps = []
    for src in cam_sources:
        s = int(src) if str(src).isdigit() else src
        c = cv2.VideoCapture(s)
        if not c.isOpened():
            print(f"  WARNING: Cannot open {src}")
        caps.append(c)

    # Relative pose accumulation: cam_c pose relative to cam_0
    # T_c0 transforms cam0_frame → cam_c_frame
    # Accumulate as list of (R, t) pairs
    extrinsic_samples = [[] for _ in range(len(cam_sources))]
    n_captured = 0

    print("Starting capture … press SPACE to capture a frame set.\n")

    while n_captured < n_frames:
        frames = []
        for cap in caps:
            ret, f = cap.read()
            frames.append(f if ret else None)

        # Display all cameras
        for ci, (frame, src) in enumerate(zip(frames, cam_sources)):
            if frame is not None:
                cv2.imshow(f"Cam {ci} — {src}", frame)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord('q'), 27):
            break

        if key != ord(' '):
            continue

        # Try to get poses in each camera frame
        poses_cam = []
        for ci, (frame, K, dist) in enumerate(zip(frames, Ks, dists)):
            if frame is None:
                poses_cam.append(None)
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids = cube.detect(gray)
            if ids is None or len(ids) < 1:
                poses_cam.append(None)
                continue
            # Global solvePnP using multiple visible face markers
            obj_all = []; img_all = []
            for c, mid in zip(corners, ids.flatten()):
                obj_all.append(cube.obj_pts_for_marker(int(mid)))
                img_all.append(c.reshape(4, 2).astype(np.float64))
            obj_stack = np.vstack(obj_all).reshape(-1, 1, 3)
            img_stack = np.vstack(img_all).reshape(-1, 1, 2)
            ok, rv, tv = cv2.solvePnP(obj_stack, img_stack, K, dist,
                                       flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                poses_cam.append((rv.ravel(), tv.ravel()))
            else:
                poses_cam.append(None)

        # Need cam0 and at least one other camera
        if poses_cam[0] is None:
            print(f"  Frame {n_captured+1}: cam0 did not detect cube — skip")
            continue

        rv0, tv0 = poses_cam[0]
        R0, _    = cv2.Rodrigues(rv0.reshape(3, 1))
        T_world_to_cam0 = np.eye(4)
        T_world_to_cam0[:3, :3] = R0
        T_world_to_cam0[:3,  3] = tv0

        for ci in range(len(cam_sources)):
            if poses_cam[ci] is None:
                continue
            rvi, tvi = poses_cam[ci]
            Ri, _    = cv2.Rodrigues(rvi.reshape(3, 1))
            T_world_to_cami = np.eye(4)
            T_world_to_cami[:3, :3] = Ri
            T_world_to_cami[:3,  3] = tvi
            # T_cw[i] = T_world_to_cami @ inv(T_world_to_cam0) ... but we store
            # world = cam0 frame, so T_cw[0] = I and T_cw[i] = T_world_to_cami @ T_cam0_to_world
            T_cam0_to_world = np.linalg.inv(T_world_to_cam0)
            T_cw_i          = T_world_to_cami @ T_cam0_to_world
            extrinsic_samples[ci].append(T_cw_i)

        n_captured += 1
        print(f"  Frame {n_captured}/{n_frames}: "
              + "  ".join(
                  f"cam{ci}={'✓' if poses_cam[ci] else '✗'}"
                  for ci in range(len(cam_sources))
              ))

    for cap in caps:
        cap.release()
    cv2.destroyAllWindows()

    # Average extrinsics
    T_cws = []
    for ci in range(len(cam_sources)):
        samps = extrinsic_samples[ci]
        if ci == 0 or not samps:
            T_cws.append(np.eye(4))
            if ci > 0:
                print(f"  WARNING: No extrinsic samples for cam{ci} — using identity")
        else:
            # Average translation
            t_avg = np.mean([T[:3, 3] for T in samps], axis=0)
            # Average rotation via log-space mean
            from pose_fusion import weighted_rotation_mean
            rvecs  = []
            for T in samps:
                rv, _ = cv2.Rodrigues(T[:3, :3])
                rvecs.append(rv.ravel())
            rv_avg = weighted_rotation_mean(rvecs, np.ones(len(rvecs)))
            R_avg, _ = cv2.Rodrigues(rv_avg.reshape(3, 1))
            T_avg = np.eye(4)
            T_avg[:3, :3] = R_avg
            T_avg[:3,  3] = t_avg
            T_cws.append(T_avg)
            print(f"  cam{ci}: averaged over {len(samps)} frames  "
                  f"t={t_avg*100} cm")

    # Save rig
    rig = CameraRig(
        n_cameras=len(cam_sources),
        K=Ks, dist=dists, T_cw=T_cws,
        labels=[f"cam{i}" for i in range(len(cam_sources))]
    )
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    rig.to_json(out_json)
    print(f"\nRig calibration saved: {out_json}")
    return rig


# ---------------------------------------------------------------------------
# Quick synthetic calibration (no physical calibration available)
# ---------------------------------------------------------------------------

def make_synthetic_intrinsics(width: int, height: int,
                               out_path: str,
                               fov_deg: float = 70.0):
    """Create a synthetic .npz calibration from known/estimated FOV.

    Use this when you cannot run the checkerboard procedure but know
    your camera's approximate horizontal FOV (check phone/webcam specs).

    Parameters
    ----------
    width, height : Frame resolution in pixels.
    out_path      : Output .npz path.
    fov_deg       : Approximate horizontal FOV in degrees.
    """
    f   = (width / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    cx  = width  / 2.0
    cy  = height / 2.0
    K   = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)
    dist = np.zeros(5, np.float64)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, K=K, dist=dist, reproj_err=0.0,
             frame_width=width, frame_height=height)
    print(f"Synthetic intrinsics saved: {out_path}")
    print(f"  f={f:.1f}  cx={cx:.1f}  cy={cy:.1f}  (FOV={fov_deg}°  {width}×{height})")
    return K, dist


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Camera calibration wizard for cube pose rig."
    )
    sub = ap.add_subparsers(dest='cmd')

    # ── intrinsics subcommand ─────────────────────────────────────────────
    p1 = sub.add_parser('intrinsics', help='Calibrate one camera intrinsics')
    p1.add_argument('--source',     required=True,
                    help='Camera index (0,1,…) or URL')
    p1.add_argument('--out',        default='outputs/cam_intrinsics.npz')
    p1.add_argument('--rows',       type=int,   default=6)
    p1.add_argument('--cols',       type=int,   default=9)
    p1.add_argument('--square-cm',  type=float, default=2.5)
    p1.add_argument('--n-frames',   type=int,   default=20)

    # ── synthetic subcommand ──────────────────────────────────────────────
    p2 = sub.add_parser('synthetic', help='Generate synthetic intrinsics from FOV')
    p2.add_argument('--width',    type=int,   required=True)
    p2.add_argument('--height',   type=int,   required=True)
    p2.add_argument('--fov',      type=float, default=70.0)
    p2.add_argument('--out',      default='outputs/cam_intrinsics.npz')

    # ── extrinsics subcommand ─────────────────────────────────────────────
    p3 = sub.add_parser('extrinsics', help='Estimate rig extrinsics')
    p3.add_argument('--sources',    nargs='+', required=True,
                    help='Source for each camera: index or URL')
    p3.add_argument('--npz-files',  nargs='+', required=True,
                    help='Intrinsics .npz for each camera')
    p3.add_argument('--out',        default='outputs/rig_calibration.json')
    p3.add_argument('--cube-side',  type=float, default=0.06)
    p3.add_argument('--n-frames',   type=int,   default=30)

    args = ap.parse_args()

    if args.cmd == 'intrinsics':
        calibrate_intrinsics(
            args.source, rows=args.rows, cols=args.cols,
            square_cm=args.square_cm, out_path=args.out,
            n_target=args.n_frames
        )
    elif args.cmd == 'synthetic':
        make_synthetic_intrinsics(
            args.width, args.height, args.out, args.fov
        )
    elif args.cmd == 'extrinsics':
        if len(args.sources) != len(args.npz_files):
            ap.error("--sources and --npz-files must have the same count")
        calibrate_extrinsics(
            args.npz_files, args.sources,
            out_json=args.out,
            cube_side_m=args.cube_side,
            n_frames=args.n_frames
        )
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
