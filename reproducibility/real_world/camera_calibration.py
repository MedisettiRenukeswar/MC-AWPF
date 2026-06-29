#!/usr/bin/env python3
"""
camera_calibration.py — Calibrate a single camera using a checkerboard.
Usage:
    python camera_calibration.py --camera-id 0 --output cam0.npz
    python camera_calibration.py --camera-id 0 --output cam0.npz --n-images 25
"""
import argparse, time
from pathlib import Path
import cv2
import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--camera-id', type=int, default=0)
    p.add_argument('--output', type=str, required=True)
    p.add_argument('--n-images', type=int, default=20,
                   help='Number of calibration images to capture')
    p.add_argument('--board-rows', type=int, default=7,
                   help='Inner corners in checkerboard rows')
    p.add_argument('--board-cols', type=int, default=9,
                   help='Inner corners in checkerboard columns')
    p.add_argument('--square-size', type=float, default=0.025,
                   help='Checkerboard square size in metres')
    return p.parse_args()

def calibrate_camera(camera_id, n_images, board_rows, board_cols, square_size, output):
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((board_rows * board_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2) * square_size

    obj_points = []
    img_points = []
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f'ERROR: Cannot open camera {camera_id}'); return

    print(f'Calibrating camera {camera_id}. Press SPACE to capture, Q to quit.')
    print(f'Target: {n_images} images.')
    captured = 0

    while captured < n_images:
        ret, frame = cap.read()
        if not ret: continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret_cb, corners = cv2.findChessboardCorners(gray, (board_cols, board_rows), None)
        vis = frame.copy()
        if ret_cb:
            cv2.drawChessboardCorners(vis, (board_cols, board_rows), corners, ret_cb)
            cv2.putText(vis, f'Board found! SPACE to capture ({captured}/{n_images})',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(vis, f'No board ({captured}/{n_images})',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow('Calibration', vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord(' ') and ret_cb:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners2)
            captured += 1
            print(f'  Captured {captured}/{n_images}')

    cap.release(); cv2.destroyAllWindows()

    if captured < 6:
        print(f'Not enough images captured ({captured}). Need at least 6.'); return

    print(f'Calibrating with {captured} images...')
    h, w = gray.shape
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, (w, h), None, None)
    print(f'Reprojection error: {ret:.4f} px')
    np.savez(output, K=K, dist=dist, reproj_err=ret)
    print(f'Saved: {output}')
    print('K:\n', K)

if __name__ == '__main__':
    args = parse_args()
    calibrate_camera(args.camera_id, args.n_images, args.board_rows,
                     args.board_cols, args.square_size, args.output)
