'''
Step 3: measure the false positive rate (FPR) at the step 2 threshold, and
draw the ROC curve.

The FPR is the fraction of background-like (multi-site) events that pass the
cut. We measure it on the 2103 keV peak in sample B, because we know those
events are multi-site. Target is never used here, so the analysis stays blind.

How to run it (from the repo root, after steps 1, 4 and 2):
    python src/step3_fpr.py

Input files:
    results/combined_predictions.npy     our classifier score and predicted energy for every event
    final_data/final_cohort_indices.npz  which events belong to samples A, B, C and Target
    results/step4/summary.json           the centre (mu) and width (sigma) of the 2103 keV peak
    results/step2/summary.json           the threshold, and the TPR at every threshold

Output files:
    results/step3/peak_2103_before_after_cut.png  the 2103 keV peak before and after the cut
    results/step3/roc_from_peaks.png              the ROC curve (TPR against FPR) and its area
    results/step3/summary.json                    the FPR and its errors (used by steps 5 and 6)
'''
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

# use the same cut as step 2
with open(RESULTS / "step2" / "summary.json") as f:
    step2 = json.load(f)
THRESHOLD = step2["threshold"]  # the same cut as step 2 (t = 0.5)

# centre and width of the 2103 keV peak, from the step 4 fit
with open(RESULTS / "step4" / "summary.json") as f:
    step4 = json.load(f)
mu = step4["peak_fits"]["SEP 2103"]["mu_keV"]
sigma = step4["peak_fits"]["SEP 2103"]["sigma_keV"]

# score and energy of the events in sample B, and each event's distance from the peak
samples = load_samples()
score, energy = samples["B"]
distance = np.abs(energy - mu)

# same windows as step 2: peak = mu +- 2 sigma, baselines 4 to 6 sigma away on each side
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


def count_events(threshold, peak_n_sigma):
    '''
    Count the events in the peak window and in the two baseline windows,
    first with all events and then with only the events that pass the cut.
    The width of the peak window can be changed, so we can check how much
    the FPR depends on it.

    Input:
        threshold: the score cut. Events with a score above it pass.
        peak_n_sigma: half-width of the peak window, in units of sigma
    Output:
        N: all events in the peak window
        B: all events in the two baseline windows together
        Nc: events in the peak window that pass the cut
        Bc: events in the baseline windows that pass the cut
        tau: peak window width divided by the total baseline width
    '''
    # which events are in each window, and which pass the cut
    in_peak = distance <= peak_n_sigma * sigma
    in_baseline = (distance >= BASELINE_INNER_N_SIGMA * sigma) & (distance <= BASELINE_OUTER_N_SIGMA * sigma)
    passes = score > threshold

    # count events in each window, before and after the cut
    N = int(np.sum(in_peak))
    B = int(np.sum(in_baseline))
    Nc = int(np.sum(in_peak & passes))
    Bc = int(np.sum(in_baseline & passes))

    # tau = peak window width / total baseline width
    peak_width = 2 * peak_n_sigma * sigma
    baseline_width = 2 * (BASELINE_OUTER_N_SIGMA - BASELINE_INNER_N_SIGMA) * sigma
    tau = peak_width / baseline_width
    return N, B, Nc, Bc, tau


def baseline_subtracted_efficiency(N, B, Nc, Bc, tau):
    '''
    Work out what fraction of the peak's own events pass the cut. The baseline
    windows tell us how many background events sit under the peak, so we
    subtract them before and after the cut.

    Input:
        N, B: events in the peak and baseline windows, before the cut
        Nc, Bc: the same counts, after the cut
        tau: peak window width divided by the total baseline width
    Output:
        the efficiency: passing peak events divided by all peak events
    '''
    # efficiency = (Nc - tau*Bc) / (N - tau*B)
    return (Nc - tau * Bc) / (N - tau * B)


# FPR at our threshold
N, B, Nc, Bc, tau = count_events(THRESHOLD, PEAK_N_SIGMA)
fpr = baseline_subtracted_efficiency(N, B, Nc, Bc, tau)
summary["windows"]["tau"] = round(tau, 3)
summary["counts_at_threshold"] = {"N": N, "B": B, "Nc": Nc, "Bc": Bc}

# Monte Carlo error propagation, the same way as step 2: redraw the four counts
# that don't overlap from a Poisson whose mean is the observed count
peak_pass = rng.poisson(Nc, N_MC)
peak_fail = rng.poisson(N - Nc, N_MC)
base_pass = rng.poisson(Bc, N_MC)
base_fail = rng.poisson(B - Bc, N_MC)

# rebuild the totals (pass + fail) and recompute the FPR for every draw
fpr_mc = baseline_subtracted_efficiency(peak_pass + peak_fail, base_pass + base_fail, peak_pass, base_pass, tau)

# middle 68% of the draws = the 1 sigma range
fpr_low, fpr_high = np.percentile(fpr_mc, [16, 84])

# binomial error for comparison: sqrt(eps * (1 - eps) / n), using the net peak count n = N - tau*B
n_net = N - tau * B
fpr_binomial_err = np.sqrt(fpr * (1 - fpr) / n_net)

summary["fpr"] = {
    "value": round(float(fpr), 4),
    "mc_std": round(float(np.std(fpr_mc)), 4),
    "mc_68_interval": [round(float(fpr_low), 4), round(float(fpr_high), 4)],
    "binomial_err": round(float(fpr_binomial_err), 4),
    "net_peak_events": round(float(n_net), 1),
}

# check: does the FPR depend on the width of the peak window?
# recompute it with peak windows of +-1.5, 2 and 3 sigma
# (the baselines stay at 4-6 sigma, so tau changes with the peak width)
summary["window_check"] = {}
fpr_by_window = []
for peak_n_sigma in [1.5, 2, 3]:
    n, b, nc, bc, t = count_events(THRESHOLD, peak_n_sigma)
    value = baseline_subtracted_efficiency(n, b, nc, bc, t)
    fpr_by_window.append(value)
    summary["window_check"][f"plus_minus_{peak_n_sigma}_sigma"] = {
        "N": n, "B": b, "Nc": nc, "Bc": bc, "tau": round(t, 3), "fpr": round(float(value), 4),
    }

# systematic error = half the spread of the three FPRs (the same rule as step 4)
# we only add it if it is bigger than the statistical error
fpr_window_syst = (max(fpr_by_window) - min(fpr_by_window)) / 2
summary["fpr"]["window_half_spread"] = round(float(fpr_window_syst), 4)
summary["fpr"]["window_syst_carried"] = bool(fpr_window_syst > np.std(fpr_mc))

# plot the 2103 keV peak before and after the cut, in 1 keV bins
plot_bins = np.arange(mu - 8 * sigma, mu + 8 * sigma + 1, 1)  # 1 keV bins, as in step 4
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(energy, bins=plot_bins, histtype="step", linewidth=1.2, label="B, all events")
ax.hist(energy[score > THRESHOLD], bins=plot_bins, histtype="step", linewidth=1.2,
        label=f"B, score > {THRESHOLD}")
# shade the peak window (orange) and the two baseline windows (grey)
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

# ROC curve: pair each threshold's TPR (from step 2) with its FPR (computed here)
thresholds = np.array(step2["tpr_curve"]["thresholds"])
tpr_curve = np.array(step2["tpr_curve"]["tpr"])
fpr_curve = []
for t in thresholds:
    fpr_curve.append(baseline_subtracted_efficiency(*count_events(t, PEAK_N_SIGMA)))
fpr_curve = np.array(fpr_curve)

# area under the curve (AUC) with the trapezoid rule
# the points run from high FPR (t = 0) to low FPR (t = 0.99), so add the (1, 1)
# and (0, 0) end points that every ROC curve has, and sort by FPR first
roc_fpr = np.concatenate([[0.0], fpr_curve, [1.0]])
roc_tpr = np.concatenate([[0.0], tpr_curve, [1.0]])
order = np.argsort(roc_fpr)
auc = np.trapezoid(roc_tpr[order], roc_fpr[order])

# FPR at a few other thresholds, for the table on the slides
summary["roc_from_peaks"] = {"auc": round(float(auc), 4)}
summary["fpr_at_other_thresholds"] = {}
for t in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
    summary["fpr_at_other_thresholds"][str(t)] = round(float(baseline_subtracted_efficiency(*count_events(t, PEAK_N_SIGMA))), 4)

# plot the ROC curve, the random-guess diagonal, and our threshold as a red dot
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

# save the numbers
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
