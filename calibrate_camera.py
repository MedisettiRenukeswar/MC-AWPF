#!/usr/bin/env python3
"""
calibrate_camera.py
===================
Calibrate a physical camera using a printed checkerboard pattern.
This is the standard checkerboard calibration procedure (Zhang 2000).
It estimates the camera intrinsic matrix K and lens distortion coefficients.

Steps
-----
1. Print the OpenCV default 9×6 checkerboard (or specify your own size).
2. Capture 15–30 images of the board from different angles and distances.
3. Run:
       python calibrate_camera.py \\
           --images "calib_images/*.jpg" \\
           --rows 6 --cols 9 \\
           --square-size 0.025 \\
           --out outputs/camera.npz

Arguments
---------
--images      Glob pattern for calibration images (quoted).
--rows        Number of INNER corners along the short axis  (default: 6).
--cols        Number of INNER corners along the long  axis  (default: 9).
--square-size Physical size of one square in metres        (default: 0.025).
--out         Output .npz path                             (default: outputs/camera.npz).
"""

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Checkerboard camera calibration (Zhang 2000)."
    )
    p.add_argument("--images",      type=str, required=True,
                   help='Glob pattern, e.g. "calib_images/*.jpg"')
    p.add_argument("--rows",        type=int, default=6,
                   help="Inner corner rows (default: 6)")
    p.add_argument("--cols",        type=int, default=9,
                   help="Inner corner columns (default: 9)")
    p.add_argument("--square-size", type=float, default=0.025,
                   help="Square side in metres (default: 0.025 = 2.5 cm)")
    p.add_argument("--out",         type=str, default="outputs/camera.npz")
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    images = sorted(glob.glob(args.images))
    if not images:
        raise SystemExit(f"No images matched: {args.images}")

    pattern = (args.cols, args.rows)   # (cols, rows) as OpenCV expects
    sq      = args.square_size

    # 3-D object points for one board view (z = 0 plane)
    objp = np.zeros((args.rows * args.cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * sq

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    obj_points = []   # 3-D world points
    img_points = []   # 2-D image points
    img_size   = None
    used       = 0

    print(f"Searching for {args.rows}×{args.cols} inner corners "
          f"(square {sq*100:.1f} cm) in {len(images)} images …")

    for pth in images:
        im = cv2.imread(pth)
        if im is None:
            print(f"  SKIP  {pth}  (unreadable)")
            continue
        gray     = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])

        ret, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not ret:
            print(f"  MISS  {pth}")
            continue

        # Sub-pixel refinement
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners2)
        used += 1
        print(f"  OK    {pth}")

    if used < 4:
        raise SystemExit(
            f"Only {used} usable image(s); need ≥ 4 for reliable calibration."
        )

    print(f"\nCalibrating from {used} images …")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    # Per-image reprojection error
    per_image_errors = []
    for objp_i, imgp_i, rv, tv in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp_i, rv, tv, K, dist)
        err = np.linalg.norm(imgp_i.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
        per_image_errors.append(err.mean())

    print(f"\nCalibration complete:")
    print(f"  RMS reprojection error : {rms:.4f} px")
    print(f"  Mean per-image error   : {np.mean(per_image_errors):.4f} px")
    print(f"  K (intrinsic matrix):\n{K}")
    print(f"  dist: {dist.ravel()}")

    Path("outputs").mkdir(parents=True, exist_ok=True)
    np.savez(args.out, K=K, dist=dist, reproj_err=rms,
             frame_width=img_size[0], frame_height=img_size[1])
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
