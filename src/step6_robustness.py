'''
Step 6 robustness checks: does the signal result (theta_NLDBD) change when we
set up the fit differently?

Each check changes ONE choice of the main fit and refits. The main fit uses
20 keV bins, only the events that pass the cut, A/B/C histograms treated as
exact, the signal width from step 4, and calibration constraints on theta_A
and theta_B. The checks are:
    bin widths of 5, 10 and 40 keV       (the signal's sigma is 3.9 keV, so 20 keV bins put it in 2 bins)
    bin edges shifted by 5, 10 and 15 keV (same 20 keV width, different bin boundaries)
    allowing for the limited number of events in the A/B/C histograms
        ("Barlow-Beeston-lite"), with 20 keV and 5 keV bins
    fitting the Target events that pass AND fail the cut together
    the signal width moved up and down by its total error from step 4
    no calibration constraints on theta_A and theta_B
The spread of theta_NLDBD over the binning checks is quoted as a systematic error.

How to run it (from the repo root, after step6_fit.py; takes about 1-2 minutes):
    python3 src/step6_robustness.py

Input files:
    results/combined_predictions.npy     our classifier score and predicted energy for every event
    final_data/final_cohort_indices.npz  which events belong to samples A, B, C and Target
    results/step4/summary.json           the signal peak's centre and width, and their errors
    results/step6/summary.json           the score cut, TPR and TPR error that the main fit used

Output files (in results/step6/):
    robustness.json   for every check: the best fit and 68% interval of theta_NLDBD, plus theta_A, B and C
    robustness.png    the same as a chart, with the main fit's interval shaded
'''
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nldbd_fit as nf
from data import RESULTS, load_samples

OUT = RESULTS / "step6"
samples = load_samples()
# signal peak from step 4, and the inputs the main step 6 fit used
with open(RESULTS / "step4" / "summary.json") as f:
    sig = json.load(f)["signal_pdf"]
with open(OUT / "summary.json") as f:
    nominal_inputs = json.load(f)["inputs"]

THR = nominal_inputs["score_threshold"]
TPR, TPR_ERR = nominal_inputs["tpr"], nominal_inputs["tpr_error"]
MU, SIGMA = sig["mu_2039_keV"], sig["sigma_2039_keV"]
# total error on the signal width = sqrt(statistical^2 + systematic^2)
SIGMA_ERR = float(np.hypot(sig["sigma_2039_err"], sig["sigma_2039_syst"]))


def run(label, group, bin_width=20, offset=0.0, sigma=SIGMA, **options):
    '''
    Refit Target with one choice changed, and report the result.

    Input:
        label: a name for this check, shown in the printout and on the chart
        group: "nominal", "binning", "model" or "signal" (which kind of check it is)
        bin_width: width of the energy bins, in keV
        offset: how far to shift the bin edges, in keV
        sigma: width of the signal peak, in keV
        **options: the model's optional extras (bb, use_fail, use_priors), see nldbd_fit.py
    Output:
        a dictionary with the best-fit theta_NLDBD, its 68% interval, and theta_A, theta_B and theta_C
    '''
    # build the model with this check's choices, fit it, and get the 68% interval
    model = nf.Model(samples, THR, MU, sigma, TPR, TPR_ERR, bin_width=bin_width,
                     low=-40 + offset, high=3260 + offset, **options)
    best, value = nf.fit(model)
    lower, upper = nf.profile_interval(model, best, value)
    row = {"label": label, "group": group, "theta_NLDBD": float(best[3]),
           "interval_68": [float(lower), float(upper)],
           "theta_A": float(best[0]), "theta_B": float(best[1]), "theta_C": float(best[2])}
    print(f"{label:42s} theta_NLDBD = {best[3]:5.2f}  [{lower:5.2f}, {upper:5.2f}]   "
          f"A {best[0]:5.0f}  B {best[1]:4.0f}  C {best[2]:4.0f}")
    return row


# the main fit first, then each check
rows = [run("Nominal (20 keV bins, passing events)", "nominal")]
for w in [5, 10, 40]:
    rows.append(run(f"Bin width {w} keV", "binning", bin_width=w))
for off in [5, 10, 15]:
    rows.append(run(f"Bin edges shifted by {off} keV", "binning", offset=off))
rows.append(run("Template statistics (Barlow-Beeston)", "model", bb=True))
rows.append(run("Template statistics, 5 keV bins", "model", bin_width=5, bb=True))
rows.append(run("Passing + failing events", "model", use_fail=True))
rows.append(run(f"Signal width +1 sigma ({SIGMA + SIGMA_ERR:.2f} keV)", "signal", sigma=SIGMA + SIGMA_ERR))
rows.append(run(f"Signal width -1 sigma ({SIGMA - SIGMA_ERR:.2f} keV)", "signal", sigma=SIGMA - SIGMA_ERR))
rows.append(run("No constraints on theta_A, theta_B", "model", use_priors=False))

nominal = rows[0]
# theta_NLDBD from the main fit and every binning check: their spread is the binning systematic
binning = [r["theta_NLDBD"] for r in rows if r["group"] in ("nominal", "binning")]
# the other checks: we report the largest shift from the main fit
others = [r for r in rows if r["group"] not in ("nominal", "binning")]
# statistical error of the main fit = half the width of its 68% interval
nominal_err = (nominal["interval_68"][1] - nominal["interval_68"][0]) / 2
summary = {
    "inputs": {"score_threshold": THR, "tpr": TPR, "tpr_error": TPR_ERR, "signal_mu_keV": MU,
               "signal_sigma_keV": SIGMA, "signal_sigma_total_err_keV": round(SIGMA_ERR, 3)},
    "variations": rows,
    "binning_systematic": {"values": [round(v, 2) for v in binning],
                           "std": round(float(np.std(binning)), 2),
                           "max_minus_min": round(float(np.ptp(binning)), 2)},
    "largest_shift_other_variations": round(float(max(abs(r["theta_NLDBD"] - nominal["theta_NLDBD"]) for r in others)), 2),
    "nominal_half_width_68": round(float(nominal_err), 2),
}
with open(OUT / "robustness.json", "w") as f:
    json.dump(summary, f, indent=2)

# chart: one row per check, with its best fit and 68% interval; the main fit's interval is shaded blue
fig, ax = plt.subplots(figsize=(9.6, 7.2))
ypos = np.arange(len(rows))[::-1]
lo, hi = nominal["interval_68"]
ax.axvspan(lo, hi, color="#257de0", alpha=0.12, lw=0, label="nominal 68% interval")
ax.axvline(nominal["theta_NLDBD"], color="#257de0", lw=1.2)
for y, r in zip(ypos, rows):
    color = "#257de0" if r["group"] == "nominal" else "#14213D"
    ax.errorbar(r["theta_NLDBD"], y,
                xerr=[[r["theta_NLDBD"] - r["interval_68"][0]], [r["interval_68"][1] - r["theta_NLDBD"]]],
                fmt="o", color=color, ms=7, capsize=4, elinewidth=1.6)
ax.set_yticks(ypos)
ax.set_yticklabels([r["label"] for r in rows], fontsize=14)
ax.tick_params(axis="x", labelsize=13)
ax.set_xlabel("theta_NLDBD (events before the cut)", fontsize=14)
ax.set_xlim(0, max(r["interval_68"][1] for r in rows) + 1.5)
# remove the top and right borders, and add light vertical grid lines
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.grid(axis="x", color="#e6e6e6")
ax.set_axisbelow(True)
ax.set_title(f"Binning spread {summary['binning_systematic']['std']:.1f} events vs statistical "
             f"+-{nominal_err:.1f}", fontsize=14, loc="left")
ax.legend(loc="upper right", fontsize=12, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "robustness.png", dpi=150)
plt.close(fig)

print(json.dumps({k: v for k, v in summary.items() if k != "variations"}, indent=2))
print(f"\nrobustness.json and robustness.png written to {OUT}")
