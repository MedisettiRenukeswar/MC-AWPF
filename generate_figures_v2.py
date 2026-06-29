"""generate_figures_v2.py — Publication figures for MC-AWPF paper v2"""

import csv, json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    'font.family':'serif','font.size':9,'axes.titlesize':10,
    'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
    'legend.fontsize':8,'figure.dpi':150,'lines.linewidth':1.8,
    'lines.markersize':5,'axes.grid':True,'grid.alpha':0.3,
    'axes.spines.top':False,'axes.spines.right':False,
})

COLORS  = {'single_best':'#E15759','unweighted_mean':'#4E79A7',
            'estimate_pose_board':'#F28E2B','sc_awpf':'#76B7B2',
            'mc_awpf':'#59A14F','awpf_no_weight':'#B07AA1',
            'awpf_no_ransac':'#FF9DA7'}
LABELS  = {'single_best':'Single-Best','unweighted_mean':'Unwtd. Mean',
            'estimate_pose_board':'EstPoseBoard','sc_awpf':'SC-AWPF',
            'mc_awpf':'MC-AWPF (Ours)','awpf_no_weight':'AWPF-NoWt',
            'awpf_no_ransac':'AWPF-NoRANSAC'}
MARKERS = {'single_best':'s','unweighted_mean':'^',
            'estimate_pose_board':'D','sc_awpf':'v',
            'mc_awpf':'o','awpf_no_weight':'P','awpf_no_ransac':'X'}

RES = Path('experiments_v2/results')
FIG = Path('figures_v2'); FIG.mkdir(exist_ok=True)

PRIMARY = ['estimate_pose_board','mc_awpf']  # main comparison
ABLATION= ['estimate_pose_board','sc_awpf','awpf_no_weight','awpf_no_ransac','mc_awpf']


def load(name):
    rows = list(csv.DictReader(open(RES/f'{name}.csv')))
    d = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        for k in ('t_err_mean','t_err_std','t_err_rmse','t_err_mae',
                  't_err_ci95_lo','t_err_ci95_hi','r_err_mean','det_rate'):
            v = row.get(k)
            if v not in (None,'None',''):
                d[row['method']][row['label']][k] = float(v)
    return d


def plot_line(ax, data, x_vals, x_labels, methods, key='t_err_rmse',
              show_ci=True, ci_key=('t_err_ci95_lo','t_err_ci95_hi')):
    for m in methods:
        y  = [data[m].get(lbl,{}).get(key) for lbl in x_labels]
        lo = [data[m].get(lbl,{}).get(ci_key[0]) for lbl in x_labels]
        hi = [data[m].get(lbl,{}).get(ci_key[1]) for lbl in x_labels]
        xc = [x_vals[i] for i,v in enumerate(y) if v is not None]
        yc = [v for v in y if v is not None]
        if not yc: continue
        ax.plot(xc, yc, color=COLORS[m], marker=MARKERS[m],
                label=LABELS[m], zorder=3)
        if show_ci:
            lc = [v for v in lo if v is not None]
            hc = [v for v in hi if v is not None]
            if len(lc)==len(xc):
                ax.fill_between(xc, lc, hc, alpha=0.12, color=COLORS[m])


def save(fig, name):
    for ext in ('png','pdf'):
        fig.savefig(FIG/f'{name}.{ext}', bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'  {FIG}/{name}.{{png,pdf}}')


# ── Fig 1: Noise ────────────────────────────────────────────────────────────

def fig_noise():
    d = load('v2_noise_study')
    noises = [0,5,10,15,20,25,30,40]
    lbls   = [f'noise={n}' for n in noises]

    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(7,3.2))

    plot_line(ax1, d, noises, lbls, PRIMARY)
    ax1.set_xlabel('Noise σ (grey levels)'); ax1.set_ylabel('Translation RMSE (cm)')
    ax1.set_title('(a) Translation Error vs. Noise')
    ax1.legend()

    for m in PRIMARY:
        y = [d[m].get(l,{}).get('t_err_std') for l in lbls]
        xc= [noises[i] for i,v in enumerate(y) if v is not None]
        yc= [v for v in y if v is not None]
        if yc: ax2.plot(xc,yc,color=COLORS[m],marker=MARKERS[m],label=LABELS[m])
    ax2.set_xlabel('Noise σ (grey levels)'); ax2.set_ylabel('Std Dev (cm)')
    ax2.set_title('(b) Estimation Stability')
    ax2.legend()
    fig.tight_layout(); save(fig,'fig1_noise_v2')


# ── Fig 2: Blur ─────────────────────────────────────────────────────────────

def fig_blur():
    d = load('v2_blur_study')
    sigmas= [0,0.5,1,1.5,2,2.5,3,4]
    lbls  = [f'blur={s:.1f}' for s in sigmas]
    fig,ax = plt.subplots(figsize=(5,3.2))
    plot_line(ax, d, sigmas, lbls, PRIMARY)
    ax.set_xlabel('Gaussian Blur σ (px)'); ax.set_ylabel('Translation RMSE (cm)')
    ax.set_title('Pose Error vs. Gaussian Blur')
    ax.legend(); fig.tight_layout(); save(fig,'fig2_blur_v2')


# ── Fig 3: Occlusion ────────────────────────────────────────────────────────

def fig_occ():
    d = load('v2_occlusion_study')
    ns   = list(range(7))
    lbls = [f'occ={n}' for n in ns]
    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(7,3.2))
    plot_line(ax1, d, ns, lbls, PRIMARY, key='det_rate', show_ci=False)
    ax1.set_xlabel('Occluded Markers'); ax1.set_ylabel('Detection Rate')
    ax1.set_title('(a) Detection Rate'); ax1.legend(); ax1.set_ylim(-0.05,1.05)
    plot_line(ax2, d, ns, lbls, PRIMARY)
    ax2.set_xlabel('Occluded Markers'); ax2.set_ylabel('Translation RMSE (cm)')
    ax2.set_title('(b) Translation Error'); ax2.legend()
    fig.tight_layout(); save(fig,'fig3_occlusion_v2')


# ── Fig 4: Camera Dropout ───────────────────────────────────────────────────

def fig_dropout():
    d = load('v2_camera_dropout')
    conds = ['all_cams_clean','cam1_heavy_noise','cam2_heavy_noise',
             'cam1_cam2_noisy','cam0_worst','all_noisy']
    short = ['All Clean','Cam1 Noisy','Cam2 Noisy',
             'Cam1+2 Noisy','Cam0 Worst','All Noisy']
    x = np.arange(len(conds)); w=0.35
    fig,ax = plt.subplots(figsize=(7,3.5))
    for i,m in enumerate(['estimate_pose_board','mc_awpf']):
        vals = [d[m].get(c,{}).get('t_err_rmse',0) for c in conds]
        ax.bar(x+(i-0.5)*w, vals, w, label=LABELS[m], color=COLORS[m], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(short,rotation=20,ha='right',fontsize=8)
    ax.set_ylabel('Translation RMSE (cm)'); ax.set_title('Robustness to Camera Degradation')
    ax.legend(); fig.tight_layout(); save(fig,'fig4_dropout_v2')


# ── Fig 5: Combined stress ───────────────────────────────────────────────────

def fig_combined():
    d = load('v2_combined_study')
    conds = ['baseline','mild_blur','heavy_blur','1_occ','2_occ','3_occ',
             'blur+2_occ','heavy_blur+3_occ']
    x = np.arange(len(conds)); w=0.25
    fig,ax = plt.subplots(figsize=(8,3.5))
    for i,m in enumerate(['estimate_pose_board','sc_awpf','mc_awpf'][:2] +['mc_awpf']):
        # just EPB and MC-AWPF for clarity
        pass
    for i,m in enumerate(['estimate_pose_board','mc_awpf']):
        vals = [d[m].get(c,{}).get('t_err_rmse',0) for c in conds]
        ax.bar(x+(i-0.5)*w, vals, w, label=LABELS[m], color=COLORS[m], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(conds,rotation=25,ha='right',fontsize=8)
    ax.set_ylabel('Translation RMSE (cm)'); ax.set_title('Combined Stress Test')
    ax.legend(); fig.tight_layout(); save(fig,'fig5_combined_v2')


# ── Fig 6: Ablation ─────────────────────────────────────────────────────────

def fig_ablation():
    d = load('v2_noise_study')
    noises= [0,5,10,15,20,25,30,40]
    lbls  = [f'noise={n}' for n in noises]
    methods_abl = ['estimate_pose_board','awpf_no_weight','awpf_no_ransac','mc_awpf']
    fig,ax = plt.subplots(figsize=(6,3.5))
    plot_line(ax, d, noises, lbls, methods_abl, show_ci=False)
    ax.set_xlabel('Noise σ (grey levels)'); ax.set_ylabel('Translation RMSE (cm)')
    ax.set_title('Ablation Study: Component Contribution (Noise)')
    ax.legend(fontsize=7); fig.tight_layout(); save(fig,'fig6_ablation_v2')


# ── Fig 7: MC-AWPF Pipeline ─────────────────────────────────────────────────

def fig_pipeline():
    fig,ax = plt.subplots(figsize=(8,3))
    ax.set_xlim(0,12); ax.set_ylim(0,4); ax.axis('off')
    boxes = [
        (0.2,2.8,'Camera 0\n(BGR Frame)','#AED6F1'),
        (0.2,1.5,'Camera 1\n(BGR Frame)','#AED6F1'),
        (0.2,0.2,'Camera N\n(BGR Frame)','#AED6F1'),
        (2.5,1.5,'ArUco Detect\n+SubPix\n(per camera)','#A9DFBF'),
        (4.8,2.5,'IPPE_SQUARE\nQuality\nScoring','#FAD7A0'),
        (4.8,0.5,'Board matchImagePoints\n+ global\nsolvePnP','#FAD7A0'),
        (7.0,1.5,'Reliability\nModel\n(per camera)','#F1948A'),
        (9.2,1.5,'Camera-RANSAC\n+ Weighted\nFusion','#D7BDE2'),
        (11.0,1.5,'Global\n6-DoF\nPose','#82E0AA'),
    ]
    for x,y,txt,col in boxes:
        r = mpatches.FancyBboxPatch((x,y-0.55),1.6,1.1,
                                     boxstyle='round,pad=0.08',
                                     facecolor=col,edgecolor='#555',linewidth=1)
        ax.add_patch(r)
        ax.text(x+0.8,y,txt,ha='center',va='center',fontsize=7,fontweight='bold')
    # Arrows
    for x0,x1,y0,y1 in [(1.8,2.5,2.8,2.0),(1.8,2.5,1.5,1.5),(1.8,2.5,0.2,1.0),
                          (4.1,4.8,1.5,2.8),(4.1,4.8,1.5,0.5),
                          (6.4,7.0,2.8,1.8),(6.4,7.0,0.5,1.2),
                          (8.6,9.2,1.5,1.5),(10.8,11.0,1.5,1.5)]:
        ax.annotate('',xy=(x1,y1),xytext=(x0,y0),
                    arrowprops=dict(arrowstyle='->',color='#333',lw=1.3))
    ax.set_title('MC-AWPF: Multi-Camera Adaptive Weighted Pose Fusion Pipeline',
                 fontsize=10,fontweight='bold')
    fig.tight_layout(); save(fig,'fig7_mcawpf_pipeline')


# ── Fig 8: Real-world results ────────────────────────────────────────────────

def fig_realworld():
    try:
        rows = list(csv.DictReader(open('real_world_evaluation/results/real_world_results.csv')))
    except FileNotFoundError:
        return
    scenes = sorted(set(r['scene'] for r in rows))
    methods_rw = ['estimate_pose_board','mc_awpf']
    x = np.arange(len(scenes)); w = 0.35
    fig,ax = plt.subplots(figsize=(7,3.5))
    data = {(r['method'],r['scene']): r for r in rows}
    for i,m in enumerate(methods_rw):
        vals = [float(data.get((m,s),{}).get('t_err_rmse',0) or 0) for s in scenes]
        lo   = [float(data.get((m,s),{}).get('t_err_ci95_lo',0) or 0) for s in scenes]
        hi   = [float(data.get((m,s),{}).get('t_err_ci95_hi',0) or 0) for s in scenes]
        bars = ax.bar(x+(i-0.5)*w, vals, w, label=LABELS[m], color=COLORS[m], alpha=0.85)
        ax.errorbar(x+(i-0.5)*w, vals,
                    yerr=[np.array(vals)-np.array(lo), np.array(hi)-np.array(vals)],
                    fmt='none', color='#333', capsize=3, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('_',' ') for s in scenes], rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('Translation RMSE (cm)')
    ax.set_title('Real-World Evaluation: All Scenes')
    ax.legend(); fig.tight_layout(); save(fig,'fig8_realworld_v2')


# ── Fig 9: Summary RMSE ─────────────────────────────────────────────────────

def fig_summary():
    experiments = {
        'Noise\n(σ=40)':     ('v2_noise_study',     'noise=40'),
        'Blur\n(σ=4.0)':     ('v2_blur_study',       'blur=4.0'),
        'Occ.\n(3 of 6)':    ('v2_occlusion_study',  'occ=3'),
        'Combined\nStress':  ('v2_combined_study',   'heavy_blur+3_occ'),
    }
    x = np.arange(len(experiments)); w = 0.22
    fig,ax = plt.subplots(figsize=(7,3.5))
    methods_s = ['single_best','estimate_pose_board','sc_awpf','mc_awpf']
    for i,m in enumerate(methods_s):
        vals = []
        for _,(csv_n,lbl) in experiments.items():
            d = load(csv_n)
            vals.append(d[m].get(lbl,{}).get('t_err_rmse',0))
        ax.bar(x+(i-1.5)*w, vals, w, label=LABELS[m], color=COLORS[m], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(list(experiments.keys()), fontsize=9)
    ax.set_ylabel('Translation RMSE (cm)')
    ax.set_title('Summary: RMSE at Most Challenging Condition per Experiment')
    ax.legend(fontsize=8); fig.tight_layout(); save(fig,'fig9_summary_v2')


if __name__ == '__main__':
    print('Generating v2 figures...')
    fig_noise(); fig_blur(); fig_occ(); fig_dropout()
    fig_combined(); fig_ablation(); fig_pipeline()
    fig_realworld(); fig_summary()
    print(f'All figures in {FIG}/')
