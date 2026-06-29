"""
synthetic_evaluation/run_synthetic_eval.py
==========================================
Comprehensive synthetic evaluation for all methods:
  A. Single-Best Marker
  B. Unweighted Mean
  C. estimatePoseBoard (OpenCV board-level PnP)
  D. Single-Camera AWPF
  E. Multi-Camera AWPF (proposed, 3 cameras)

Ablation variants:
  AWPF-no-weight    : uniform weights, RANSAC on
  AWPF-no-ransac    : inv-var weights, RANSAC off
  AWPF-no-mc        : single camera, full AWPF
  MC-AWPF-full      : proposed

Experiments: noise, blur, occlusion, rotation, distance.
N_TRIALS Monte Carlo per condition.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import csv, json, time, traceback
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from scipy import stats

from synthetic_scene import SyntheticBoard
from mc_awpf.mc_synthetic_scene import MultiCameraRig
from mc_awpf.mc_awpf import MultiCameraAWPF, CameraRig
from pose_fusion import AdaptiveWeightedPoseFusion, MarkerPose, weighted_rotation_mean
from utils import refine_corners, compute_reprojection_error

# ── Config ──────────────────────────────────────────────────────────────────

N_TRIALS    = 40
RNG_SEED    = 42
OUT_DIR     = Path(__file__).parent.parent / 'experiments_v2' / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)

BOARD       = SyntheticBoard(cols=3, rows=2, marker_size=0.05, marker_sep=0.012)
RIG_GEN     = MultiCameraRig(n_cameras=3, board=BOARD)

GT_RVEC_BASE = np.array([0.05, 0.08, 0.03])
GT_TVEC_BASE = np.array([0.01, -0.005, 0.45])

K, DIST = BOARD.K, BOARD.dist

METHODS = ['single_best','unweighted_mean','estimate_pose_board',
           'sc_awpf','mc_awpf',
           'awpf_no_weight','awpf_no_ransac']


# ── estimatePoseBoard wrapper ───────────────────────────────────────────────

def estimate_pose_board(gray, K, dist):
    """OpenCV board-level PnP via matchImagePoints."""
    aruco_dict = BOARD.aruco_dict
    params     = BOARD.params
    c, ids, _  = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    if ids is None or len(ids) == 0:
        return None, None, False
    c_ref = refine_corners(gray, c)
    try:
        obj_pts, img_pts = BOARD.board.matchImagePoints(c_ref, ids)
        if obj_pts is None or len(obj_pts) < 4:
            return None, None, False
        ok, rv, tv = cv2.solvePnP(obj_pts, img_pts, K, dist,
                                   flags=cv2.SOLVEPNP_ITERATIVE)
        return rv.ravel() if ok else None, tv.ravel() if ok else None, ok
    except Exception:
        return None, None, False


# ── Single-camera methods ───────────────────────────────────────────────────

def sc_methods(gray, K, dist, use_ransac=True, uniform_weights=False):
    """Run all single-camera methods on one frame. Returns dict of results."""
    aruco_dict = BOARD.aruco_dict
    params     = BOARD.params
    c, ids, _  = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    results    = {m: {'detected': False} for m in
                  ['single_best','unweighted_mean','sc_awpf',
                   'awpf_no_weight','awpf_no_ransac']}

    if ids is None or len(ids) == 0:
        return results

    c_ref = refine_corners(gray, c)
    half  = BOARD.marker_size / 2.0
    flat  = np.array([[-half,half,0],[half,half,0],
                      [half,-half,0],[-half,-half,0]], np.float64)
    poses = []
    for corner, mid in zip(c_ref, ids.flatten()):
        img_pts = corner.reshape(4,2).astype(np.float64)
        ok,rv,tv = cv2.solvePnP(flat, img_pts, K, dist,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok: continue
        reproj = compute_reprojection_error(img_pts,rv,tv,K,dist,BOARD.marker_size)
        poses.append(MarkerPose(int(mid),rv.ravel(),tv.ravel(),reproj))

    if not poses:
        return results

    def _fill(name, rvec, tvec):
        results[name] = {'detected':True,'rvec':rvec,'tvec':tvec}

    # Single-best
    best = min(poses, key=lambda p: p.reproj_err)
    _fill('single_best', best.rvec, best.tvec)

    # Unweighted mean
    tm = np.mean([p.tvec for p in poses], axis=0)
    rm = weighted_rotation_mean([p.rvec for p in poses], np.ones(len(poses)))
    _fill('unweighted_mean', rm, tm)

    # SC-AWPF (full)
    fp = AdaptiveWeightedPoseFusion(use_outlier_reject=True).fuse(poses)
    if fp: _fill('sc_awpf', fp.rvec, fp.tvec)

    # Ablation: no weights (uniform)
    fp_nw = AdaptiveWeightedPoseFusion(epsilon_floor=1e10,
                                        use_outlier_reject=True).fuse(poses)
    if fp_nw: _fill('awpf_no_weight', fp_nw.rvec, fp_nw.tvec)

    # Ablation: no RANSAC
    fp_nr = AdaptiveWeightedPoseFusion(use_outlier_reject=False).fuse(poses)
    if fp_nr: _fill('awpf_no_ransac', fp_nr.rvec, fp_nr.tvec)

    return results


# ── MC-AWPF ─────────────────────────────────────────────────────────────────

def run_mc_awpf(frames, board):
    mc = MultiCameraAWPF(RIG_GEN.rig, marker_size=0.05)
    bgr = [cv2.cvtColor(f,cv2.COLOR_GRAY2BGR) if f.ndim==2 else f for f in frames]
    obs_list, fused = mc.estimate(bgr, board=board)
    if fused:
        return {'detected':True,'rvec':fused.rvec,'tvec':fused.tvec,
                'n_inliers':fused.n_inliers}
    return {'detected':False}


# ── Metrics ─────────────────────────────────────────────────────────────────

def _rot_err_deg(rv_est, rv_gt):
    Re,_ = cv2.Rodrigues(np.asarray(rv_est).reshape(3,1))
    Rg,_ = cv2.Rodrigues(np.asarray(rv_gt).reshape(3,1))
    tr   = np.clip((np.trace(Re.T@Rg)-1)/2, -1, 1)
    return float(np.degrees(np.arccos(tr)))


# ── Generic experiment runner ───────────────────────────────────────────────

def run_experiment(name, conditions, scene_fn):
    print(f"\n{'='*60}")
    print(f"Experiment: {name}  (N_TRIALS={N_TRIALS})")
    print(f"{'='*60}")
    rng      = np.random.default_rng(RNG_SEED)
    all_rows = []

    for cond in conditions:
        lbl = cond['label']
        trial_data = defaultdict(list)

        for trial in range(N_TRIALS):
            try:
                gray, gt_rvec, gt_tvec, frames = scene_fn(cond, rng)

                # Single-camera methods on cam0
                sc_res = sc_methods(gray, K, DIST)
                epb_rv, epb_tv, epb_ok = estimate_pose_board(gray, K, DIST)

                # MC-AWPF
                mc_res = run_mc_awpf(frames, BOARD.board)

                all_res = {**sc_res,
                           'estimate_pose_board': {
                               'detected': epb_ok,
                               'rvec': epb_rv, 'tvec': epb_tv
                           } if epb_ok else {'detected':False},
                           'mc_awpf': mc_res}

                for method, res in all_res.items():
                    if not res.get('detected',False): continue
                    if res.get('rvec') is None: continue
                    t_err = np.linalg.norm(res['tvec'] - gt_tvec)*100
                    r_err = _rot_err_deg(res['rvec'], gt_rvec)
                    trial_data[method].append({'t_err':t_err,'r_err':r_err})

            except Exception as e:
                pass

        # Aggregate
        for method in METHODS:
            td = trial_data[method]
            n  = len(td)
            base = {**cond, 'method':method, 'n_detected':n,
                    'det_rate': n/N_TRIALS}
            if n < 2:
                base.update({'t_err_mean':None,'t_err_std':None,
                             't_err_median':None,'t_err_rmse':None,
                             't_err_mae':None,'t_err_ci95_lo':None,
                             't_err_ci95_hi':None,'r_err_mean':None})
            else:
                t = np.array([d['t_err'] for d in td])
                r = np.array([d['r_err'] for d in td])
                boot = [np.mean(rng.choice(t,len(t),replace=True)) for _ in range(1000)]
                ci_lo,ci_hi = np.percentile(boot,[2.5,97.5])
                base.update({
                    't_err_mean':   float(t.mean()),
                    't_err_std':    float(t.std()),
                    't_err_median': float(np.median(t)),
                    't_err_rmse':   float(np.sqrt((t**2).mean())),
                    't_err_mae':    float(np.abs(t).mean()),
                    't_err_ci95_lo':float(ci_lo),
                    't_err_ci95_hi':float(ci_hi),
                    'r_err_mean':   float(r.mean()),
                })
            all_rows.append(base)

        print(f"  {lbl:30s}: " + " | ".join(
            f"{m[:4]}={trial_data[m][0]['t_err']:.2f}" if trial_data[m] else f"{m[:4]}=N/A"
            for m in ['single_best','sc_awpf','mc_awpf'][:3]
        ))

    if all_rows:
        p = OUT_DIR / f"{name}.csv"
        fieldnames = list(all_rows[0].keys())
        with open(p,'w',newline='') as f:
            csv.DictWriter(f,fieldnames=fieldnames).writeheader()
            csv.DictWriter(f,fieldnames=fieldnames).writerows(all_rows)
        print(f"  → {p}")
    return all_rows


# ── Experiment definitions ──────────────────────────────────────────────────

def exp_noise():
    conds = [{'label':f'noise={n}','noise_std':n} for n in [0,5,10,15,20,25,30,40]]
    def fn(c,rng):
        rv = GT_RVEC_BASE + rng.normal(0,.02,3)
        tv = GT_TVEC_BASE + rng.normal(0,.005,3)
        frames,_ = RIG_GEN.render_frames(rv,tv,noise_std=c['noise_std'])
        return frames[0], rv, tv, frames
    return run_experiment('v2_noise_study', conds, fn)

def exp_blur():
    conds = [{'label':f'blur={s:.1f}','blur_sigma':s} for s in [0,0.5,1,1.5,2,2.5,3,4]]
    def fn(c,rng):
        rv = GT_RVEC_BASE + rng.normal(0,.02,3)
        tv = GT_TVEC_BASE + rng.normal(0,.005,3)
        n  = rng.uniform(5,12)
        frames,_ = RIG_GEN.render_frames(rv,tv,blur_sigma=c['blur_sigma'],noise_std=n)
        return frames[0], rv, tv, frames
    return run_experiment('v2_blur_study', conds, fn)

def exp_occlusion():
    all_ids = BOARD.all_marker_ids()
    conds = [{'label':f'occ={n}','n_occ':n} for n in range(len(all_ids)+1)]
    def fn(c,rng):
        rv = GT_RVEC_BASE + rng.normal(0,.02,3)
        tv = GT_TVEC_BASE + rng.normal(0,.005,3)
        n  = c['n_occ']
        occ= tuple(rng.choice(all_ids,size=n,replace=False).tolist()) if n>0 else ()
        frames,_ = RIG_GEN.render_frames(rv,tv,noise_std=rng.uniform(5,12),occlude_ids=occ)
        return frames[0], rv, tv, frames
    return run_experiment('v2_occlusion_study', conds, fn)

def exp_camera_dropout():
    """Specific to MC-AWPF: degrade or disable individual cameras."""
    conds = [
        {'label':'all_cams_clean',   'cam_noise':[5,5,5]},
        {'label':'cam1_heavy_noise', 'cam_noise':[5,40,5]},
        {'label':'cam2_heavy_noise', 'cam_noise':[5,5,40]},
        {'label':'cam1_cam2_noisy',  'cam_noise':[5,30,30]},
        {'label':'cam0_worst',       'cam_noise':[40,5,5]},
        {'label':'all_noisy',        'cam_noise':[25,25,25]},
    ]
    def fn(c,rng):
        rv = GT_RVEC_BASE + rng.normal(0,.02,3)
        tv = GT_TVEC_BASE + rng.normal(0,.005,3)
        frames,_ = RIG_GEN.render_frames(rv,tv,per_cam_noise=c['cam_noise'])
        return frames[0], rv, tv, frames
    return run_experiment('v2_camera_dropout', conds, fn)

def exp_combined():
    conds = [
        {'label':'baseline',         'blur':0,'noise':5,'n_occ':0},
        {'label':'mild_blur',        'blur':1,'noise':10,'n_occ':0},
        {'label':'heavy_blur',       'blur':3,'noise':20,'n_occ':0},
        {'label':'1_occ',            'blur':0,'noise':10,'n_occ':1},
        {'label':'2_occ',            'blur':0,'noise':10,'n_occ':2},
        {'label':'3_occ',            'blur':0,'noise':10,'n_occ':3},
        {'label':'blur+2_occ',       'blur':2,'noise':15,'n_occ':2},
        {'label':'heavy_blur+3_occ', 'blur':3,'noise':25,'n_occ':3},
    ]
    def fn(c,rng):
        rv  = GT_RVEC_BASE + rng.normal(0,.02,3)
        tv  = GT_TVEC_BASE + rng.normal(0,.005,3)
        occ = tuple(rng.choice(BOARD.all_marker_ids(),size=c['n_occ'],replace=False).tolist()) \
              if c['n_occ']>0 else ()
        frames,_ = RIG_GEN.render_frames(rv,tv,blur_sigma=c['blur'],
                                          noise_std=c['noise'],occlude_ids=occ)
        return frames[0], rv, tv, frames
    return run_experiment('v2_combined_study', conds, fn)


# ── Statistical tests ───────────────────────────────────────────────────────

def run_wilcoxon_tests(csv_name, method_a='single_best', method_b='mc_awpf'):
    """Paired Wilcoxon signed-rank test across conditions."""
    rows = list(csv.DictReader(open(OUT_DIR/f'{csv_name}.csv')))
    data = defaultdict(dict)
    for row in rows:
        if row.get('t_err_mean') not in (None,'None',''):
            data[row['method']][row['label']] = {
                'mean': float(row['t_err_mean']),
                'std':  float(row['t_err_std'])  if row.get('t_err_std')  not in (None,'None','') else 0,
                'n':    int(float(row['n_detected'])),
            }

    labels = sorted(set(data[method_a]) & set(data[method_b]))
    if len(labels) < 3:
        return None

    means_a = [data[method_a][l]['mean'] for l in labels]
    means_b = [data[method_b][l]['mean'] for l in labels]

    # Wilcoxon signed-rank (paired)
    try:
        stat, p_val = stats.wilcoxon(means_a, means_b, alternative='greater')
        effect = np.mean(np.array(means_a) - np.array(means_b))
        return {'statistic':float(stat), 'p_value':float(p_val),
                'mean_diff':float(effect), 'n_conditions':len(labels)}
    except Exception:
        return None


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("MC-AWPF Synthetic Evaluation")
    print(f"Board: {BOARD.cols}×{BOARD.rows}, marker={BOARD.marker_size*100:.0f}cm")
    print(f"Rig: {RIG_GEN.n_cameras} cameras")
    print(f"N_TRIALS={N_TRIALS}")

    all_results = {}
    all_results['noise']    = exp_noise()
    all_results['blur']     = exp_blur()
    all_results['occ']      = exp_occlusion()
    all_results['dropout']  = exp_camera_dropout()
    all_results['combined'] = exp_combined()

    # Wilcoxon tests
    print("\n=== Wilcoxon Signed-Rank Tests (MC-AWPF vs Single-Best) ===")
    stat_results = {}
    for exp_name in ['v2_noise_study','v2_blur_study','v2_combined_study']:
        r = run_wilcoxon_tests(exp_name, 'single_best', 'mc_awpf')
        if r:
            print(f"  {exp_name:30s}: p={r['p_value']:.4f} mean_diff={r['mean_diff']:.3f}cm")
            stat_results[exp_name] = r

    with open(OUT_DIR/'wilcoxon_tests.json','w') as f:
        json.dump(stat_results, f, indent=2)

    print("\nAll experiments complete.")
    print(f"Results: {OUT_DIR}")
