# DSC 291 — Majorana Demonstrator final project

Abishek Mahesh, Jaisurya Sundarbabu, Nisaj Patel, Rudy Ramachandran.

## Results (nominal group analysis)

| Quantity | Pre-cut events |
| --- | ---: |
| Maximum-likelihood NLDBD yield | 4.88 |
| Integer estimate (rounded MLE) | 5 |
| One-sided asymptotic 90% upper confidence limit | 10.50 |
| Median expected upper limit (background-only sensitivity) | 4.68 |
| Expected 16th–84th percentile band | 2.38–9.10 |

The nominal score cut is `score > 0.5`. Limits use a one-sided asymptotic profile-likelihood threshold of 1.642374, not an exact coverage construction. Sensitivity is conditional on fixed calibration templates and auxiliary measurements. The nominal excess is 1.42 sigma, not a discovery.

## Repository layout

- `docs/project_description.md`: assignment requirements.
- `midterm_predictions/` and `final_data/`: provided predictions and cohort indices.
- `src/`: analysis code for steps 1–8 and robustness checks.
- `results/`: generated plots, arrays and JSON summaries.
- `presentation/`: individual and combined presentation files.
- `report/main.tex` and `report/main.pdf`: editable LaTeX and compiled ten-page report.

Prediction rows 0 and 1 come from two separate Gradescope submissions. The original waveform order is retained in `results/combined_predictions.npy`.

## Reproduce the analysis

From the repository root, use Python 3 and create an isolated environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run in dependency order (Step 4 supplies the fitted peak windows required by Steps 2 and 3):

```sh
python src/step1_spectra.py
python src/step4_signal_pdf.py
python src/step2_threshold_tpr.py
python src/step3_fpr.py
python src/step5_apply_cut.py --threshold 0.5
python src/step6_fit.py --tpr 1.0 --tpr-err 0.0319
python src/step6_robustness.py
python src/step7_upper_limit.py
python src/step8_sensitivity.py --toys 300 --seed 291
```

If calibration results are changed, update these arguments and rerun downstream steps consistently.

## Report

The source references figures in `../results/` relative to `report/`. Compile from that directory with a TeX Live installation (pdfLaTeX, AMS math, Latin Modern, geometry, booktabs, graphicx, xcolor, caption, hyperref, fancyhdr and microtype):

```sh
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The report contains the fit, limit, sensitivity, calibration details and limitations.
