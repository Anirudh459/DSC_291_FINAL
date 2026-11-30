"""Step 3: false positive rate (FPR) from the 2103 keV peak in B, at the step 2 threshold.

Run from the repo root (after steps 1, 4 and 2):
    python src/step3_fpr.py

Reads:
    results/combined_predictions.npy     (via load_samples() in src/data.py)
    final_data/final_cohort_indices.npz  (via load_samples())
    results/step4/summary.json           (fitted mu and sigma of the 2103 keV peak)
    results/step2/summary.json           (threshold t*, TPR and the TPR(t) curve)

Writes:
    results/step3/peak_2103_before_after_cut.png  section 3.5
    results/step3/roc_from_peaks.png              section 3.6
    results/step3/summary.json                    FPR and its errors at t* (used by steps 5, 6)

Section numbers (3.1, 3.2, ...) match LOCAL_FINAL_PROJECT_PLAN.md.
Target is never used here (blind analysis, Lecture6 p. 12).
"""
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np

from data import RESULTS, load_samples

OUT = RESULTS / "step3"
OUT.mkdir(parents=True, exist_ok=True)

N_MC = 100_000                       # Monte Carlo draws for the FPR uncertainty
rng = np.random.default_rng(291)     # fixed seed, so results are reproducible

summary = {}

# ---------------------------------------------------------------------------
# 3.1 Threshold from step 2, and windows around the 2103 keV peak in B
# ---------------------------------------------------------------------------
with open(RESULTS / "step2" / "summary.json") as f:
    step2 = json.load(f)
THRESHOLD = step2["threshold"]  # the same cut as step 2 (t = 0.5)

with open(RESULTS / "step4" / "summary.json") as f:
    step4 = json.load(f)
mu = step4["peak_fits"]["SEP 2103"]["mu_keV"]
sigma = step4["peak_fits"]["SEP 2103"]["sigma_keV"]

samples = load_samples()
score, energy = samples["B"]
distance = np.abs(energy - mu)

# Same window recipe as step 2: peak = mu +- 2 sigma, baselines 4 to 6 sigma away on each side.
PEAK_N_SIGMA = 2
BASELINE_INNER_N_SIGMA = 4
BASELINE_OUTER_N_SIGMA = 6

summary["threshold"] = THRESHOLD
summary["windows"] = {
    "mu_keV": mu,
    "sigma_keV": sigma,
    "peak_keV": [round(mu - PEAK_N_SIGMA * sigma, 2), round(mu + PEAK_N_SIGMA * sigma, 2)],
    "baseline_low_keV": [round(mu - BASELINE_OUTER_N_SIGMA * sigma, 2), round(mu - BASELINE_INNER_N_SIGMA * sigma, 2)],
    "baseline_high_keV": [round(mu + BASELINE_INNER_N_SIGMA * sigma, 2), round(mu + BASELINE_OUTER_N_SIGMA * sigma, 2)],
}


# ---------------------------------------------------------------------------
# 3.2 Baseline-subtracted FPR at t* (Lecture5 pp. 7-9)
# ---------------------------------------------------------------------------
def count_events(threshold, peak_n_sigma):
    """Return N, B, Nc, Bc and tau for one threshold and one peak-window width."""
    in_peak = distance <= peak_n_sigma * sigma
    in_baseline = (distance >= BASELINE_INNER_N_SIGMA * sigma) & (distance <= BASELINE_OUTER_N_SIGMA * sigma)
    passes = score > threshold

    N = int(np.sum(in_peak))
    B = int(np.sum(in_baseline))
    Nc = int(np.sum(in_peak & passes))
    Bc = int(np.sum(in_baseline & passes))

    peak_width = 2 * peak_n_sigma * sigma
    baseline_width = 2 * (BASELINE_OUTER_N_SIGMA - BASELINE_INNER_N_SIGMA) * sigma
    tau = peak_width / baseline_width
    return N, B, Nc, Bc, tau


def baseline_subtracted_efficiency(N, B, Nc, Bc, tau):
    """epsilon = (Nc - tau*Bc) / (N - tau*B), Lecture5 p. 8."""
    return (Nc - tau * Bc) / (N - tau * B)


N, B, Nc, Bc, tau = count_events(THRESHOLD, PEAK_N_SIGMA)
fpr = baseline_subtracted_efficiency(N, B, Nc, Bc, tau)
summary["windows"]["tau"] = round(tau, 3)
summary["counts_at_threshold"] = {"N": N, "B": B, "Nc": Nc, "Bc": Bc}

# ---------------------------------------------------------------------------
# 3.3 Uncertainty on the FPR (same method as step 2, section 2.3)
# ---------------------------------------------------------------------------
# Monte Carlo error propagation (Lecture6 p. 25): the four non-overlapping
# counts are independent Poisson counts.
peak_pass = rng.poisson(Nc, N_MC)
peak_fail = rng.poisson(N - Nc, N_MC)
base_pass = rng.poisson(Bc, N_MC)
base_fail = rng.poisson(B - Bc, N_MC)
fpr_mc = baseline_subtracted_efficiency(peak_pass + peak_fail, base_pass + base_fail, peak_pass, base_pass, tau)
fpr_low, fpr_high = np.percentile(fpr_mc, [16, 84])

# Binomial error for comparison (Lecture6 p. 6), using the net peak count N - tau*B
n_net = N - tau * B
fpr_binomial_err = np.sqrt(fpr * (1 - fpr) / n_net)

summary["fpr"] = {
    "value": round(float(fpr), 4),
    "mc_std": round(float(np.std(fpr_mc)), 4),
    "mc_68_interval": [round(float(fpr_low), 4), round(float(fpr_high), 4)],
    "binomial_err": round(float(fpr_binomial_err), 4),
    "net_peak_events": round(float(n_net), 1),
}

# ---------------------------------------------------------------------------
# 3.4 Check: does the FPR depend on the peak-window width? (Lecture6 pp. 7-9)
# ---------------------------------------------------------------------------
# Baselines stay at 4-6 sigma; tau changes with the peak width.
summary["window_check"] = {}
fpr_by_window = []
for peak_n_sigma in [1.5, 2, 3]:
    n, b, nc, bc, t = count_events(THRESHOLD, peak_n_sigma)
    value = baseline_subtracted_efficiency(n, b, nc, bc, t)
    fpr_by_window.append(value)
    summary["window_check"][f"plus_minus_{peak_n_sigma}_sigma"] = {
        "N": n, "B": b, "Nc": nc, "Bc": bc, "tau": round(t, 3), "fpr": round(float(value), 4),
    }

# Systematic = half the spread, as in step 4 section 4.7.
# Only carried if it is bigger than the statistical error (plan, step 3 checks).
fpr_window_syst = (max(fpr_by_window) - min(fpr_by_window)) / 2
summary["fpr"]["window_half_spread"] = round(float(fpr_window_syst), 4)
summary["fpr"]["window_syst_carried"] = bool(fpr_window_syst > np.std(fpr_mc))

# ---------------------------------------------------------------------------
# 3.5 The 2103 keV peak before and after the cut
# ---------------------------------------------------------------------------
plot_bins = np.arange(mu - 8 * sigma, mu + 8 * sigma + 1, 1)  # 1 keV bins, as in step 4
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(energy, bins=plot_bins, histtype="step", linewidth=1.2, label="B, all events")
ax.hist(energy[score > THRESHOLD], bins=plot_bins, histtype="step", linewidth=1.2,
        label=f"B, score > {THRESHOLD}")
ax.axvspan(mu - PEAK_N_SIGMA * sigma, mu + PEAK_N_SIGMA * sigma, color="C1", alpha=0.15, label="peak window")
for side in [-1, 1]:
    low = mu + side * BASELINE_INNER_N_SIGMA * sigma
    high = mu + side * BASELINE_OUTER_N_SIGMA * sigma
    ax.axvspan(min(low, high), max(low, high), color="gray", alpha=0.15,
               label="baseline windows" if side == -1 else None)
ax.set_xlabel("Reconstructed energy [keV]")
ax.set_ylabel("counts / keV")
ax.set_title(f"2103 keV peak in B: N = {N}, B = {B}, Nc = {Nc}, Bc = {Bc}, tau = {tau:.2f}", fontsize=10)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "peak_2103_before_after_cut.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3.6 ROC curve from the two peaks (Lecture3 pp. 29-32; HW2 Problem 2 Part 3)
# ---------------------------------------------------------------------------
# Pair each threshold's TPR (step 2) with its FPR (this step).
thresholds = np.array(step2["tpr_curve"]["thresholds"])
tpr_curve = np.array(step2["tpr_curve"]["tpr"])
fpr_curve = []
for t in thresholds:
    fpr_curve.append(baseline_subtracted_efficiency(*count_events(t, PEAK_N_SIGMA)))
fpr_curve = np.array(fpr_curve)

# Area under the curve with the trapezoid rule. The points run from high FPR
# (t = 0) to low FPR (t = 0.99), so add the (1, 1) and (0, 0) end points
# every ROC curve has (Lecture3 p. 30) and sort by FPR first.
roc_fpr = np.concatenate([[0.0], fpr_curve, [1.0]])
roc_tpr = np.concatenate([[0.0], tpr_curve, [1.0]])
order = np.argsort(roc_fpr)
auc = np.trapezoid(roc_tpr[order], roc_fpr[order])

summary["roc_from_peaks"] = {"auc": round(float(auc), 4)}
summary["fpr_at_other_thresholds"] = {}
for t in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
    summary["fpr_at_other_thresholds"][str(t)] = round(float(baseline_subtracted_efficiency(*count_events(t, PEAK_N_SIGMA))), 4)

tpr_at_threshold = step2["tpr"]["value"]
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(fpr_curve, tpr_curve, marker=".", linewidth=1, label=f"from the peaks (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="random guess")
ax.plot([fpr], [tpr_at_threshold], "o", color="C3", label=f"t* = {THRESHOLD}: FPR = {fpr:.3f}, TPR = {tpr_at_threshold:.3f}")
ax.set_xlabel("FPR (2103 keV peak in B)")
ax.set_ylabel("TPR (1592 keV peak in A)")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.1)
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "roc_from_peaks.png", dpi=150)
plt.close(fig)

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
