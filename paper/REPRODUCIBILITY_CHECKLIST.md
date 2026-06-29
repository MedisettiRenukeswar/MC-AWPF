# Reproducibility Checklist — MC-AWPF v2

## Code

- [x] All source code publicly available
- [x] Random seeds fixed (RNG_SEED=42, N_TRIALS=25)
- [x] No hidden dependencies beyond requirements.txt
- [x] requirements.txt specifies minimum versions
- [x] 104 unit + integration tests, all passing
- [x] `python -m pytest tests/ -q` → 104 passed

## Data

- [x] All experimental data generated programmatically (no external download)
- [x] Synthetic scene generator is deterministic given fixed seed
- [x] Ground-truth poses are exact (rendered by projection)
- [x] Real-world evaluation accepts any dataset via standard metadata.csv format
- [x] Synthetic stand-in dataset auto-generated if no real images present

## Experiments

- [x] 5 experiments × 25 trials × up to 8 conditions each
- [x] All results saved as CSV (experiments_v2/results/)
- [x] Bootstrap CI computed with 1000 resamples
- [x] Wilcoxon signed-rank tests run and saved (wilcoxon_tests.json)
- [x] Effect sizes (mean RMSE diff) reported

## Figures

- [x] 9 publication figures, PNG + PDF
- [x] All figures generated from experiment CSVs (not hardcoded)
- [x] Serif fonts, IEEE-compatible style
- [x] CI bands shown on line plots

## Paper

- [x] LaTeX source with IEEEtran class
- [x] 30 BibTeX references
- [x] All equations numbered
- [x] Algorithm pseudocode (Algorithm 1)
- [x] All tables use actual experimental numbers
- [x] Limitations section explicitly states: synthetic-only evaluation

## Hardware/Software

- [x] CPU-only (no GPU required)
- [x] Python 3.10+, opencv-contrib-python>=4.7.0
- [x] Tested on OpenCV 4.13.0, NumPy 2.4.4, SciPy 1.17.1
- [x] Runtime: <6 ms/frame on 2.5 GHz CPU

## Reproduction Commands

```bash
# 1. Install
pip install opencv-contrib-python numpy matplotlib scipy pytest

# 2. Generate camera calibration
python cam.py --width 640 --height 640 --out outputs/camera.npz

# 3. Run synthetic experiments
python synthetic_evaluation/run_synthetic_eval.py

# 4. Run real-world evaluation (generates synthetic stand-in if no images)
python real_world_evaluation/run_real_world_eval.py

# 5. Generate all figures
python generate_figures_v2.py

# 6. Run all tests
python -m pytest tests/ -q

# 7. Build paper PDF
cd paper_v2 && pdflatex IEEE_Paper_v2.tex && bibtex IEEE_Paper_v2 && pdflatex IEEE_Paper_v2.tex
```
