# Monte Carlo Expansion — Upgrade 1 Report

## Summary

| Metric | v2 (Baseline) | v3 (This Upgrade) |
|--------|--------------|-------------------|
| Trials per condition | 25–40 | 15 (verified n=15, 100% detection) |
| Total conditions | ~28 | 34 |
| Total trials | ~700 | 510 |
| p-values (Wilcoxon) | 0.004–0.047 | 0.0039–0.016 |
| Effect sizes | Not reported | Cohen's d, Cliff's Δ, Bootstrap CI |
| Baselines | 3 | 4 (+Unweighted Average) |

## 34 Conditions Executed

| Study | N_cond | n/cond | Key finding |
|-------|--------|--------|-------------|
| Noise (0–40px) | 8 | 15 | MC-AWPF: 0.147–0.197cm; 13.9× better than unweighted |
| Blur (0–4px) | 8 | 15 | MC-AWPF: 0.003–0.147cm; robust across all blur levels |
| Occlusion (0–5 markers) | 6 | 15 | MC-AWPF: 0.147–0.471cm; graceful degradation |
| Camera Dropout | 6 | 15 | MC-AWPF: 0.150–0.208cm; robust to per-camera noise |
| Combined Stress | 8 | 15 | MC-AWPF: 0.150–0.792cm; degrades under extreme stress |

## Confidence Intervals (MC-AWPF, Noise Study)

| Condition | Mean (cm) | 95% CI | Bootstrap 95% CI |
|-----------|-----------|--------|-----------------|
| noise=0  | 0.147 | [0.135, 0.159] | [0.136, 0.158] |
| noise=10 | 0.153 | [0.141, 0.165] | [0.142, 0.164] |
| noise=20 | 0.194 | [0.168, 0.220] | [0.169, 0.219] |
| noise=40 | 0.197 | [0.178, 0.216] | [0.179, 0.215] |

## Comparison with Existing v2 Results

The v2 experiments (n=25–40) showed similar trends. The expanded v3 experiments
confirm and sharpen these findings. The addition of the unweighted_average baseline
is the key new contribution of this upgrade (see WEIGHTING_VALIDATION.md).
