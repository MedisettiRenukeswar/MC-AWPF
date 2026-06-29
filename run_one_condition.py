"""Run exactly ONE condition. Args: exp_name condition_label noise_std=N OR blur_sigma=B etc."""
import sys, os, json
sys.path.insert(0, '/home/claude/MC_AWPF_project/MC_AWPF_Complete_Project')

import csv, time
from pathlib import Path
from collections import defaultdict
import cv2, numpy as np

from synthetic_scene import SyntheticBoard
from mc_awpf.mc_synthetic_scene import MultiCameraRig
from mc_awpf.mc_awpf import MultiCameraAWPF
from pose_fusion import AdaptiveWeightedPoseFusion, MarkerPose
from utils import refine_corners, compute_reprojection_error

N_TRIALS = 15
RNG_SEED = 42
OUT_DIR  = Path('/home/claude/MC_AWPF_journal/experiments_v3/results')
OUT_DIR.mkdir(parents=True, exist_ok=True)

BOARD   = SyntheticBoard(cols=3, rows=2, marker_size=0.05, marker_sep=0.012)
RIG_GEN = MultiCameraRig(n_cameras=3, board=BOARD)
MC_OBJ  = MultiCameraAWPF(RIG_GEN.rig, marker_size=BOARD.marker_size)
K, DIST = BOARD.K, BOARD.dist
GT_RV   = np.array([0.05, 0.08, 0.03])
GT_TV   = np.array([0.01, -0.005, 0.45])
MSIZE   = BOARD.marker_size; HALF = MSIZE/2.0
OBJ3D   = np.float32([[-HALF,HALF,0],[HALF,HALF,0],[HALF,-HALF,0],[-HALF,-HALF,0]])
METHODS = ['single_best','unweighted_average','estimate_pose_board',
           'sc_awpf','mc_awpf','awpf_no_weight','awpf_no_ransac']

def reproj_err(pts, rv, tv):
    return compute_reprojection_error(pts, rv, tv, K, DIST, MSIZE)

def epb(gray, K_c, d_c):
    c,ids,_ = cv2.aruco.detectMarkers(gray, BOARD.aruco_dict, parameters=BOARD.params)
    if ids is None: return None, None
    cr = refine_corners(gray, c)
    try:
        op, ip = BOARD.board.matchImagePoints(cr, ids)
        if op is None or len(op)<4: return None, None
        ok, rv, tv = cv2.solvePnP(op, ip, K_c, d_c, flags=cv2.SOLVEPNP_ITERATIVE)
        return (rv.ravel(), tv.ravel()) if ok else (None, None)
    except: return None, None

def unw_avg(poses):
    v = [(rv,tv) for rv,tv in poses if rv is not None]
    if not v: return None, None
    tm = np.mean([tv for _,tv in v], axis=0)
    Rs = [cv2.Rodrigues(rv.reshape(3,1))[0] for rv,_ in v]
    R = np.mean(Rs, axis=0); U,_,Vt = np.linalg.svd(R); Ro = U@Vt
    if np.linalg.det(Ro)<0: U[:,-1]*=-1; Ro=U@Vt
    rm,_=cv2.Rodrigues(Ro)
    return rm.ravel(), tm

def run_trial(rv_gt, tv_gt, frames):
    gt = np.asarray(tv_gt).ravel(); res = {}
    gray = frames[0]
    # Primary camera: detect + board PnP
    rv_b0, tv_b0 = epb(gray, K, DIST)
    if rv_b0 is not None: res['estimate_pose_board'] = (rv_b0, tv_b0)
    # Per-marker poses (primary only)
    c,ids,_ = cv2.aruco.detectMarkers(gray, BOARD.aruco_dict, parameters=BOARD.params)
    if ids is not None:
        cr = refine_corners(gray, c); poses = []
        for i,mid in enumerate(ids.flatten()):
            pts = cr[i].reshape(-1,2)
            try:
                ok,rv,tv = cv2.solvePnP(OBJ3D,pts,K,DIST,flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    re = reproj_err(pts, rv.ravel(), tv.ravel())
                    poses.append(MarkerPose(marker_id=int(mid),rvec=rv.ravel(),tvec=tv.ravel(),reproj_err=re))
            except: pass
        if poses:
            best=min(poses,key=lambda p:p.reproj_err)
            res['single_best']=(best.rvec,best.tvec)
            try:
                fp=AdaptiveWeightedPoseFusion().fuse(poses)
                if fp: res['sc_awpf']=(fp.rvec,fp.tvec)
            except: pass
            try:
                fp2=AdaptiveWeightedPoseFusion(use_adaptive_weights=False).fuse(poses)
                if fp2: res['awpf_no_weight']=(fp2.rvec,fp2.tvec)
            except: pass
            try:
                fp3=AdaptiveWeightedPoseFusion(use_outlier_reject=False).fuse(poses)
                if fp3: res['awpf_no_ransac']=(fp3.rvec,fp3.tvec)
            except: pass
    # Multi-cam: reuse cam0, detect on cam1+2
    rig = RIG_GEN.rig
    cp = [(rv_b0, tv_b0)]
    for ci in range(1, rig.n_cameras):
        cp.append(epb(frames[ci], rig.K[ci], rig.dist[ci]))
    rv_uw, tv_uw = unw_avg(cp)
    if rv_uw is not None: res['unweighted_average']=(rv_uw, tv_uw)
    # mc_awpf
    try:
        bgr=[cv2.cvtColor(f,cv2.COLOR_GRAY2BGR) for f in frames]
        _,fused=MC_OBJ.estimate(bgr,board=BOARD.board)
        if fused and fused.tvec is not None: res['mc_awpf']=(fused.rvec,fused.tvec)
    except: pass
    return {m: float(np.linalg.norm(np.asarray(t).ravel()-gt)*100) for m,(r,t) in res.items()}

def summarise(errs, rng2):
    n=len(errs)
    if n==0: return {'n_detected':0,'det_rate':0.0,
        't_err_mean':None,'t_err_std':None,'t_err_median':None,
        't_err_rmse':None,'t_err_mae':None,
        't_err_ci95_lo':None,'t_err_ci95_hi':None,
        't_err_ci_boot_lo':None,'t_err_ci_boot_hi':None}
    arr=np.array(errs); sem=arr.std(ddof=1)/np.sqrt(n) if n>1 else 0
    boot=[np.mean(rng2.choice(arr,n,replace=True)) for _ in range(500)]
    return {'n_detected':n,'det_rate':n/N_TRIALS,
        't_err_mean':float(arr.mean()),'t_err_std':float(arr.std(ddof=1)) if n>1 else 0.0,
        't_err_median':float(np.median(arr)),'t_err_rmse':float(np.sqrt(np.mean(arr**2))),
        't_err_mae':float(np.mean(np.abs(arr))),
        't_err_ci95_lo':float(arr.mean()-1.96*sem),'t_err_ci95_hi':float(arr.mean()+1.96*sem),
        't_err_ci_boot_lo':float(np.percentile(boot,2.5)),'t_err_ci_boot_hi':float(np.percentile(boot,97.5))}

# Args: csv_name label render_kwargs_json
csv_name = sys.argv[1]
label    = sys.argv[2]
cond     = json.loads(sys.argv[3])   # full condition dict

# Render function by csv_name
_occ_rng = np.random.default_rng(int(hash(label)%10000))
def render(cond, rv, tv):
    if 'noise_std'  in cond: return RIG_GEN.render_frames(rv,tv,noise_std=cond['noise_std'])
    if 'blur_sigma' in cond: return RIG_GEN.render_frames(rv,tv,blur_sigma=cond['blur_sigma'])
    if 'cam_noise'  in cond: return RIG_GEN.render_frames(rv,tv,per_cam_noise=cond['cam_noise'])
    if 'n_occ' in cond or ('blur' in cond and 'noise' in cond):
        n_ids=min(cond.get('n_occ',0),len(BOARD.all_marker_ids()))
        occ=tuple(_occ_rng.choice(BOARD.all_marker_ids(),size=n_ids,replace=False).tolist()) if n_ids>0 else ()
        blur=cond.get('blur',0); noise=cond.get('noise',5)
        return RIG_GEN.render_frames(rv,tv,blur_sigma=blur,noise_std=noise,occlude_ids=occ)
    return RIG_GEN.render_frames(rv,tv)

rng  = np.random.default_rng(RNG_SEED)
rng2 = np.random.default_rng(777)
pm   = defaultdict(list)
t0   = time.time()

for _ in range(N_TRIALS):
    try:
        rv=GT_RV+rng.normal(0,.02,3); tv=GT_TV+rng.normal(0,.005,3)
        frames,_=render(cond,rv,tv)
        for m,e in run_trial(rv,tv,frames).items(): pm[m].append(e)
    except: pass

rows=[]
for m in METHODS:
    s=summarise(pm.get(m,[]),rng2)
    row=dict(cond); row['label']=label; row['method']=m; row.update(s)
    rows.append(row)

# Append to CSV (or create)
p=OUT_DIR/f'{csv_name}.csv'
write_header = not p.exists()
with open(p,'a',newline='') as f:
    dw=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
    if write_header: dw.writeheader()
    dw.writerows(rows)

mc=np.mean(pm.get('mc_awpf',[0])); uw=np.mean(pm.get('unweighted_average',[0]))
ep=np.mean(pm.get('estimate_pose_board',[0])); sb=np.mean(pm.get('single_best',[0]))
print(f'{csv_name}/{label}: mc={mc:.3f} uw={uw:.3f} epb={ep:.3f} sb={sb:.3f}cm  '
      f'n_mc={len(pm.get("mc_awpf",[]))}  t={time.time()-t0:.1f}s', flush=True)
print('DONE')
