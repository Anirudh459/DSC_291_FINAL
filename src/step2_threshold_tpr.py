"""Step 2: score threshold and true positive rate (TPR) from the 1592 keV peak in A.

Run from the repo root (after steps 1 and 4):
    python src/step2_threshold_tpr.py

Reads:
    results/combined_predictions.npy     (via load_samples() in src/data.py)
    final_data/final_cohort_indices.npz  (via load_samples())
    results/step4/summary.json           (fitted mu and sigma of the 1592 keV peak)

Writes:
    results/step2/tpr_vs_threshold.png            section 2.4
    results/step2/peak_1592_before_after_cut.png  section 2.5
    results/step2/summary.json                    threshold t*, TPR and its errors, TPR(t) curve (used by steps 3, 5, 6)

Section numbers (2.1, 2.2, ...) match LOCAL_FINAL_PROJECT_PLAN.md.
Target is never used here (blind analysis, Lecture6 p. 12).
"""
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np

from data import RESULTS, load_samples

OUT = RESULTS / "step2"
OUT.mkdir(parents=True, exist_ok=True)

# The cut: keep events with score > THRESHOLD (Lecture3 p. 19).
# 0.5 is the threshold used in the lectures and HW2 Problem 2 Part 2 (Lecture3 p. 27).
THRESHOLD = 0.5

N_MC = 100_000                       # Monte Carlo draws for the TPR uncertainty
rng = np.random.default_rng(291)     # fixed seed, so results are reproducible

summary = {}

# ---------------------------------------------------------------------------
# 2.1 Peak and baseline windows around the 1592 keV peak in A
# ---------------------------------------------------------------------------
samples = load_samples()
score, energy = samples["A"]

with open(RESULTS / "step4" / "summary.json") as f:
    step4 = json.load(f)
mu = step4["peak_fits"]["DEP 1592"]["mu_keV"]
sigma = step4["peak_fits"]["DEP 1592"]["sigma_keV"]

# Peak window: mu +- 2 sigma (about 95% of the peak, section 4.5).
# Baseline windows: 4 to 6 sigma away on each side. Each side is 2 sigma wide,
# so together they are as wide as the peak window and tau = 1, like the
# single-site example in Lecture5 p. 8 (Lecture3 p. 35).
PEAK_N_SIGMA = 2
BASELINE_INNER_N_SIGMA = 4
BASELINE_OUTER_N_SIGMA = 6

distance = np.abs(energy - mu)
in_peak = distance <= PEAK_N_SIGMA * sigma
in_baseline = (distance >= BASELINE_INNER_N_SIGMA * sigma) & (distance <= BASELINE_OUTER_N_SIGMA * sigma)

peak_width = 2 * PEAK_N_SIGMA * sigma
baseline_width = 2 * (BASELINE_OUTER_N_SIGMA - BASELINE_INNER_N_SIGMA) * sigma
tau = peak_width / baseline_width

summary["windows"] = {
    "mu_keV": mu,
    "sigma_keV": sigma,
    "peak_keV": [round(mu - PEAK_N_SIGMA * sigma, 2), round(mu + PEAK_N_SIGMA * sigma, 2)],
    "baseline_low_keV": [round(mu - BASELINE_OUTER_N_SIGMA * sigma, 2), round(mu - BASELINE_INNER_N_SIGMA * sigma, 2)],
    "baseline_high_keV": [round(mu + BASELINE_INNER_N_SIGMA * sigma, 2), round(mu + BASELINE_OUTER_N_SIGMA * sigma, 2)],
    "tau": round(tau, 3),
}


# ---------------------------------------------------------------------------
# 2.2 Baseline-subtracted efficiency (Lecture5 pp. 7-9)
# ---------------------------------------------------------------------------
def count_events(threshold):
    """Return N, B, Nc, Bc for one threshold (names as on Lecture5 p. 8)."""
    passes = score > threshold
    N = int(np.sum(in_peak))
    B = int(np.sum(in_baseline))
    Nc = int(np.sum(in_peak & passes))
    Bc = int(np.sum(in_baseline & passes))
    return N, B, Nc, Bc


def baseline_subtracted_efficiency(N, B, Nc, Bc):
    """epsilon = (Nc - tau*Bc) / (N - tau*B), Lecture5 p. 8."""
    return (Nc - tau * Bc) / (N - tau * B)


N, B, Nc, Bc = count_events(THRESHOLD)
tpr = baseline_subtracted_efficiency(N, B, Nc, Bc)

# ---------------------------------------------------------------------------
# 2.3 Uncertainty on the TPR
# ---------------------------------------------------------------------------
# Monte Carlo error propagation (Lecture6 p. 25): the four counts that do not
# overlap (peak pass, peak fail, baseline pass, baseline fail) are independent
# Poisson counts. Draw each many times and recompute epsilon every time.
peak_pass = rng.poisson(Nc, N_MC)
peak_fail = rng.poisson(N - Nc, N_MC)
base_pass = rng.poisson(Bc, N_MC)
base_fail = rng.poisson(B - Bc, N_MC)
tpr_mc = baseline_subtracted_efficiency(peak_pass + peak_fail, base_pass + base_fail, peak_pass, base_pass)

# Near 100% the spread is lopsided, so quote the central 68% interval as well as the std.
tpr_low, tpr_high = np.percentile(tpr_mc, [16, 84])

# Binomial error for comparison (Lecture6 p. 6), using the net peak count N - tau*B.
# It is 0 when epsilon = 1, which is one reason the Monte Carlo is preferred.
n_net = N - tau * B
tpr_binomial_err = np.sqrt(max(tpr * (1 - tpr), 0) / n_net)

summary["threshold"] = THRESHOLD
summary["threshold_source"] = "Lecture3 p. 27 / HW2 Problem 2 Part 2 default cut; score > threshold passes"
summary["counts_at_threshold"] = {"N": N, "B": B, "Nc": Nc, "Bc": Bc}
summary["tpr"] = {
    "value": round(float(tpr), 4),
    "mc_std": round(float(np.std(tpr_mc)), 4),
    "mc_68_interval": [round(float(tpr_low), 4), round(float(tpr_high), 4)],
    "binomial_err": round(float(tpr_binomial_err), 4),
    "net_peak_events": round(float(n_net), 1),
}

# ---------------------------------------------------------------------------
# 2.4 TPR for every threshold (one axis of the ROC curve, Lecture3 pp. 29-30)
# ---------------------------------------------------------------------------
thresholds = np.arange(0.0, 1.0, 0.01)
tpr_curve = []
for t in thresholds:
    tpr_curve.append(baseline_subtracted_efficiency(*count_events(t)))
tpr_curve = np.array(tpr_curve)

# Saved so step 3 can pair each TPR with its FPR for the ROC curve
summary["tpr_curve"] = {
    "thresholds": [round(float(t), 2) for t in thresholds],
    "tpr": [round(float(value), 4) for value in tpr_curve],
}

summary["tpr_at_other_thresholds"] = {}
for t in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
    summary["tpr_at_other_thresholds"][str(t)] = round(float(baseline_subtracted_efficiency(*count_events(t))), 4)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(thresholds, tpr_curve, linewidth=1.5, label="baseline-subtracted TPR (1592 keV peak, A)")
ax.axvline(THRESHOLD, color="gray", linestyle=":", label=f"t* = {THRESHOLD}")
ax.errorbar([THRESHOLD], [tpr], yerr=[[tpr - tpr_low], [tpr_high - tpr]], fmt="o", color="C3",
            label=f"TPR at t* = {tpr:.3f}  (68%: {tpr_low:.3f} to {tpr_high:.3f})")
ax.set_xlabel("score threshold t (keep score > t)")
ax.set_ylabel("TPR")
ax.set_ylim(0, 1.1)
ax.legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "tpr_vs_threshold.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2.5 The 1592 keV peak before and after the cut
# ---------------------------------------------------------------------------
plot_bins = np.arange(mu - 8 * sigma, mu + 8 * sigma + 1, 1)  # 1 keV bins, as in step 4
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(energy, bins=plot_bins, histtype="step", linewidth=1.2, label="A, all events")
ax.hist(energy[score > THRESHOLD], bins=plot_bins, histtype="step", linewidth=1.2,
        label=f"A, score > {THRESHOLD}")
ax.axvspan(mu - PEAK_N_SIGMA * sigma, mu + PEAK_N_SIGMA * sigma, color="C1", alpha=0.15, label="peak window")
for side in [-1, 1]:
    low = mu + side * BASELINE_INNER_N_SIGMA * sigma
    high = mu + side * BASELINE_OUTER_N_SIGMA * sigma
    ax.axvspan(min(low, high), max(low, high), color="gray", alpha=0.15,
               label="baseline windows" if side == -1 else None)
ax.set_xlabel("Reconstructed energy [keV]")
ax.set_ylabel("counts / keV")
ax.set_title(f"1592 keV peak in A: N = {N}, B = {B}, Nc = {Nc}, Bc = {Bc}, tau = {tau:.2f}", fontsize=10)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "peak_1592_before_after_cut.png", dpi=150)
plt.close(fig)

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
