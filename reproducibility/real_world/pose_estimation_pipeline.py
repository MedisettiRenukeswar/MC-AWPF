#!/usr/bin/env python3
"""
pose_estimation_pipeline.py — Live multi-camera pose estimation display.
Usage:
    python pose_estimation_pipeline.py --rig real_world_data/calibrated/rig.json
"""
import argparse, sys, os
sys.path.insert(0, '/home/claude/MC_AWPF_project/MC_AWPF_Complete_Project')
from pathlib import Path
import cv2, numpy as np
from mc_awpf.mc_awpf import MultiCameraAWPF, CameraRig
from synthetic_scene import SyntheticBoard

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rig', required=True)
    p.add_argument('--cameras', nargs='+', type=int, default=[0,1,2])
    args = p.parse_args()

    BOARD = SyntheticBoard(cols=3, rows=2, marker_size=0.05, marker_sep=0.012)
    rig   = CameraRig.from_json(args.rig)
    mc    = MultiCameraAWPF(rig, marker_size=BOARD.marker_size)

    caps = [cv2.VideoCapture(cid) for cid in args.cameras]
    print('Press Q to quit.')
    while True:
        frames = []
        for cap in caps:
            ret, frame = cap.read()
            if ret: frames.append(frame)
            else: frames.append(np.zeros((480,640,3),np.uint8))
        _, fused = mc.estimate(frames, board=BOARD.board)
        vis = frames[0].copy()
        if fused:
            tv = fused.tvec
            rv = fused.rvec
            txt = f'MC-AWPF: x={tv[0]:.3f} y={tv[1]:.3f} z={tv[2]:.3f}m'
            cv2.putText(vis, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.imshow('MC-AWPF Live', vis)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    for cap in caps: cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__': main()
