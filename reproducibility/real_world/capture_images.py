#!/usr/bin/env python3
"""
capture_images.py — Synchronized multi-camera image capture for real-world eval.
Usage:
    python capture_images.py --experiment expA_baseline --n-frames 30
Press SPACE to capture, Q to quit.
"""
import argparse, time
from pathlib import Path
import cv2
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', required=True)
    p.add_argument('--cameras', nargs='+', type=int, default=[0,1,2])
    p.add_argument('--n-frames', type=int, default=30)
    p.add_argument('--output', default='real_world_data/raw')
    args = p.parse_args()

    out_dir = Path(args.output) / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)

    caps = []
    for cid in args.cameras:
        cap = cv2.VideoCapture(cid)
        if not cap.isOpened():
            print(f'WARNING: Cannot open camera {cid}')
            caps.append(None)
        else:
            caps.append(cap)
    active = [(i, cid, cap) for i, (cid, cap) in enumerate(zip(args.cameras, caps)) if cap is not None]

    print(f'Capturing for experiment: {args.experiment}')
    print(f'Active cameras: {[cid for _,cid,_ in active]}')
    print(f'Press SPACE to capture ({args.n_frames} frames), Q to quit.')

    captured = 0
    while captured < args.n_frames:
        frames = {}
        for idx, cid, cap in active:
            ret, frame = cap.read()
            if ret: frames[idx] = frame

        # Show primary camera
        if 0 in frames:
            vis = frames[0].copy()
            cv2.putText(vis, f'Experiment: {args.experiment} ({captured}/{args.n_frames})',
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Camera 0 (primary)', vis)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'): break
        if key == ord(' '):
            frame_id = f'{captured+1:03d}'
            for idx, cid, _ in active:
                if idx in frames:
                    path = out_dir / f'cam{cid}_frame_{frame_id}.jpg'
                    cv2.imwrite(str(path), frames[idx])
            captured += 1
            print(f'  Captured frame {frame_id}')

    for _, _, cap in active: cap.release()
    cv2.destroyAllWindows()
    print(f'Done. {captured} frames saved to {out_dir}')

if __name__ == '__main__':
    main()
