#!/bin/bash
# Run all 34 experimental conditions.
# Edit N_TRIALS in run_one_condition.py before running (default=15, for paper use 100).
# Estimated time: ~14 min for n=100, ~2 min for n=15.

PY="python run_one_condition.py"
OUT="experiments_v3/results"
mkdir -p $OUT

echo "=== NOISE STUDY (8 conditions) ==="
for n in 0 5 10 15 20 25 30 40; do
  $PY v3_noise_study "noise=$n" "{\"label\":\"noise=$n\",\"noise_std\":$n}"
done

echo "=== BLUR STUDY (8 conditions) ==="
for b in 0 0.5 1 1.5 2 2.5 3 4; do
  $PY v3_blur_study "blur=$b" "{\"label\":\"blur=$b\",\"blur_sigma\":$b}"
done

echo "=== OCCLUSION STUDY (6 conditions) ==="
for n in 0 1 2 3 4 5; do
  $PY v3_occlusion_study "occ=$n" "{\"label\":\"occ=$n\",\"n_occ\":$n}"
done

echo "=== CAMERA DROPOUT (6 conditions) ==="
$PY v3_camera_dropout "all_cams_clean"   '{"label":"all_cams_clean","cam_noise":[5,5,5]}'
$PY v3_camera_dropout "cam1_heavy_noise" '{"label":"cam1_heavy_noise","cam_noise":[5,40,5]}'
$PY v3_camera_dropout "cam2_heavy_noise" '{"label":"cam2_heavy_noise","cam_noise":[5,5,40]}'
$PY v3_camera_dropout "cam1_cam2_noisy"  '{"label":"cam1_cam2_noisy","cam_noise":[5,30,30]}'
$PY v3_camera_dropout "cam0_worst"       '{"label":"cam0_worst","cam_noise":[40,5,5]}'
$PY v3_camera_dropout "all_noisy"        '{"label":"all_noisy","cam_noise":[25,25,25]}'

echo "=== COMBINED STRESS (8 conditions) ==="
$PY v3_combined_study "baseline"           '{"label":"baseline","blur":0,"noise":5,"n_occ":0}'
$PY v3_combined_study "mild_blur"          '{"label":"mild_blur","blur":1,"noise":10,"n_occ":0}'
$PY v3_combined_study "heavy_blur"         '{"label":"heavy_blur","blur":3,"noise":20,"n_occ":0}'
$PY v3_combined_study "1_occ"              '{"label":"1_occ","blur":0,"noise":10,"n_occ":1}'
$PY v3_combined_study "2_occ"              '{"label":"2_occ","blur":0,"noise":10,"n_occ":2}'
$PY v3_combined_study "3_occ"              '{"label":"3_occ","blur":0,"noise":10,"n_occ":3}'
$PY v3_combined_study "blur+2_occ"         '{"label":"blur+2_occ","blur":2,"noise":15,"n_occ":2}'
$PY v3_combined_study "heavy_blur+3_occ"   '{"label":"heavy_blur+3_occ","blur":3,"noise":25,"n_occ":3}'

echo ""
echo "ALL 34 CONDITIONS COMPLETE"
echo "Results in: $OUT"
ls -lh $OUT/
