#!/usr/bin/env python3
"""
evaluate_real_data.py — Run all MC-AWPF methods on collected real-world images.

Usage:
    python evaluate_real_data.py \
        --rig real_world_data/calibrated/rig.json \
        --data real_world_data/raw/ \
        --output real_world_data/results/

Directory structure expected:
    data/
        expA_baseline/
            cam0_frame_001.jpg
            cam1_frame_001.jpg
            cam2_frame_001.jpg
            ...
        expB_distance/ ...
"""
import sys, os, argparse, csv, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, '/home/claude/MC_AWPF_project/MC_AWPF_Complete_Project')

from pathlib import Path
import cv2
import numpy as np
from collections import defaultdict

from mc_awpf.mc_awpf import MultiCameraAWPF, CameraRig
from pose_fusion import AdaptiveWeightedPoseFusion, MarkerPose
from utils import refine_corners, compute_reprojection_error

def load_rig(rig_json_path):
    return CameraRig.from_json(rig_json_path)

def get_frame_groups(data_dir):
    """Find synchronized frame groups: {frame_id: {cam_idx: path}}."""
    data_dir = Path(data_dir)
    groups = defaultdict(dict)
    for img_path in sorted(data_dir.glob('cam*_frame_*.jpg')):
        parts = img_path.stem.split('_')
        cam_idx = int(parts[0].replace('cam', ''))
        frame_id = '_'.join(parts[2:])  # e.g. "001"
        groups[frame_id][cam_idx] = img_path
    return groups

def run_all_methods(frames, rig, board, aruco_dict, params, marker_size):
    """Run all pose estimation methods on a synchronized frame set."""
    from synthetic_scene import SyntheticBoard
    HALF = marker_size / 2
    OBJ3D = np.float32([[-HALF,HALF,0],[HALF,HALF,0],[HALF,-HALF,0],[-HALF,-HALF,0]])
    MSIZE = marker_size
    results = {}

    # Primary camera (cam0)
    K0, d0 = rig.K[0], rig.dist[0]
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    c, ids, _ = cv2.aruco.detectMarkers(gray0, aruco_dict, parameters=params)

    if ids is not None and len(ids) > 0:
        cr = refine_corners(gray0, c)
        # estimate_pose_board
        try:
            op, ip = board.matchImagePoints(cr, ids)
            if op is not None and len(op) >= 4:
                ok, rv, tv = cv2.solvePnP(op, ip, K0, d0, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok: results['estimate_pose_board'] = (rv.ravel(), tv.ravel())
        except: pass
        # per-marker
        poses = []
        for i, mid in enumerate(ids.flatten()):
            pts = cr[i].reshape(-1, 2)
            try:
                ok, rv, tv = cv2.solvePnP(OBJ3D, pts, K0, d0, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    re = compute_reprojection_error(pts, rv.ravel(), tv.ravel(), K0, d0, MSIZE)
                    poses.append(MarkerPose(marker_id=int(mid),rvec=rv.ravel(),tvec=tv.ravel(),reproj_err=re))
            except: pass
        if poses:
            best = min(poses, key=lambda p: p.reproj_err)
            results['single_best'] = (best.rvec, best.tvec)
            try:
                fp = AdaptiveWeightedPoseFusion().fuse(poses)
                if fp: results['sc_awpf'] = (fp.rvec, fp.tvec)
            except: pass

    # Unweighted average
    cam_poses = []
    for ci in range(len(frames)):
        K_c, d_c = rig.K[ci], rig.dist[ci]
        gc = cv2.cvtColor(frames[ci], cv2.COLOR_BGR2GRAY)
        c2, ids2, _ = cv2.aruco.detectMarkers(gc, aruco_dict, parameters=params)
        if ids2 is not None:
            cr2 = refine_corners(gc, c2)
            try:
                op2, ip2 = board.matchImagePoints(cr2, ids2)
                if op2 is not None and len(op2) >= 4:
                    ok, rv2, tv2 = cv2.solvePnP(op2, ip2, K_c, d_c, flags=cv2.SOLVEPNP_ITERATIVE)
                    if ok: cam_poses.append((rv2.ravel(), tv2.ravel())); continue
            except: pass
        cam_poses.append((None, None))
    valid = [(rv,tv) for rv,tv in cam_poses if rv is not None]
    if valid:
        tm = np.mean([tv for _,tv in valid], axis=0)
        Rs = [cv2.Rodrigues(rv.reshape(3,1))[0] for rv,_ in valid]
        R = np.mean(Rs, axis=0); U,_,Vt=np.linalg.svd(R); Ro=U@Vt
        if np.linalg.det(Ro)<0: U[:,-1]*=-1; Ro=U@Vt
        rm,_=cv2.Rodrigues(Ro)
        results['unweighted_average'] = (rm.ravel(), tm)

    # MC-AWPF
    try:
        mc = MultiCameraAWPF(rig, marker_size=marker_size)
        _, fused = mc.estimate(frames, board=board)
        if fused and fused.tvec is not None:
            results['mc_awpf'] = (fused.rvec, fused.tvec)
    except: pass

    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rig', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--marker-size', type=float, default=0.05)
    args = p.parse_args()

    from synthetic_scene import SyntheticBoard
    BOARD = SyntheticBoard(cols=3, rows=2, marker_size=args.marker_size, marker_sep=0.012)
    rig   = load_rig(args.rig)
    Path(args.output).mkdir(parents=True, exist_ok=True)

    METHODS = ['single_best','unweighted_average','estimate_pose_board','sc_awpf','mc_awpf']
    rows = []

    for exp_dir in sorted(Path(args.data).iterdir()):
        if not exp_dir.is_dir(): continue
        print(f'Processing: {exp_dir.name}')
        groups = get_frame_groups(exp_dir)
        for frame_id, cam_paths in sorted(groups.items()):
            n_cams = rig.n_cameras
            if len(cam_paths) < n_cams:
                print(f'  Frame {frame_id}: only {len(cam_paths)} cameras, need {n_cams}'); continue
            frames = [cv2.imread(str(cam_paths[i])) for i in range(n_cams)]
            if any(f is None for f in frames):
                print(f'  Frame {frame_id}: failed to load some images'); continue
            res = run_all_methods(frames, rig, BOARD.board, BOARD.aruco_dict, BOARD.params, args.marker_size)
            row = {'experiment': exp_dir.name, 'frame_id': frame_id}
            for m in METHODS:
                if m in res:
                    rv, tv = res[m]
                    row[f'{m}_tx'] = float(tv[0]); row[f'{m}_ty'] = float(tv[1]); row[f'{m}_tz'] = float(tv[2])
                    row[f'{m}_rx'] = float(rv[0]); row[f'{m}_ry'] = float(rv[1]); row[f'{m}_rz'] = float(rv[2])
                    row[f'{m}_detected'] = 1
                else:
                    row[f'{m}_detected'] = 0
            rows.append(row)

    out_csv = Path(args.output) / 'real_world_results.csv'
    if rows:
        with open(out_csv, 'w', newline='') as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader(); dw.writerows(rows)
        print(f'Saved: {out_csv}')
    else:
        print('No results collected. Check data directory structure.')

if __name__ == '__main__':
    main()
