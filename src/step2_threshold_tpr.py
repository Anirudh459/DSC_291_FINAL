'''
Step 2: choose the score cut and measure the true positive rate (TPR).

The TPR is the fraction of signal-like events that pass the cut. We measure it
on the 1592 keV peak in sample A, because we know those events are signal-like.
Target is never used here, so the analysis stays blind.

How to run it (from the repo root, after steps 1 and 4):
    python src/step2_threshold_tpr.py

Input files:
    results/combined_predictions.npy     our classifier score and predicted energy for every event
    final_data/final_cohort_indices.npz  which events belong to samples A, B, C and Target
    results/step4/summary.json           the centre (mu) and width (sigma) of the 1592 keV peak

Output files:
    results/step2/tpr_vs_threshold.png            the TPR at every threshold from 0 to 0.99
    results/step2/peak_1592_before_after_cut.png  the 1592 keV peak before and after the cut
    results/step2/summary.json                    the threshold, the TPR and its errors (used by steps 3, 5 and 6)
'''
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np

from data import RESULTS, load_samples

OUT = RESULTS / "step2"
OUT.mkdir(parents=True, exist_ok=True)

# the cut: keep events with score > THRESHOLD
# 0.5 is the standard default threshold
THRESHOLD = 0.5

N_MC = 100_000                       # Monte Carlo draws for the TPR uncertainty
rng = np.random.default_rng(291)     # fixed seed, so results are reproducible

summary = {}

# score and energy of the events in sample A
samples = load_samples()
score, energy = samples["A"]

# centre and width of the 1592 keV peak, from the step 4 fit
with open(RESULTS / "step4" / "summary.json") as f:
    step4 = json.load(f)
mu = step4["peak_fits"]["DEP 1592"]["mu_keV"]
sigma = step4["peak_fits"]["DEP 1592"]["sigma_keV"]

# peak window: mu +- 2 sigma (holds about 95% of the peak)
# baseline windows: 4 to 6 sigma away on each side. Each side is 2 sigma wide,
# so together they are as wide as the peak window and tau = 1
PEAK_N_SIGMA = 2
BASELINE_INNER_N_SIGMA = 4
BASELINE_OUTER_N_SIGMA = 6

# which events fall in the peak window and which in the baseline windows
distance = np.abs(energy - mu)
in_peak = distance <= PEAK_N_SIGMA * sigma
in_baseline = (distance >= BASELINE_INNER_N_SIGMA * sigma) & (distance <= BASELINE_OUTER_N_SIGMA * sigma)

# tau = peak window width / total baseline width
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


def count_events(threshold):
    '''
    Count the events in the peak window and in the two baseline windows,
    first with all events and then with only the events that pass the cut.

    Input:
        threshold: the score cut. Events with a score above it pass.
    Output:
        N: all events in the peak window
        B: all events in the two baseline windows together
        Nc: events in the peak window that pass the cut
        Bc: events in the baseline windows that pass the cut
    '''
    # events that pass the cut
    passes = score > threshold

    # count events in each window, before and after the cut
    N = int(np.sum(in_peak))
    B = int(np.sum(in_baseline))
    Nc = int(np.sum(in_peak & passes))
    Bc = int(np.sum(in_baseline & passes))
    return N, B, Nc, Bc


def baseline_subtracted_efficiency(N, B, Nc, Bc):
    '''
    Work out what fraction of the peak's own events pass the cut. The baseline
    windows tell us how many background events sit under the peak, so we
    subtract them before and after the cut.

    Input:
        N, B: events in the peak and baseline windows, before the cut
        Nc, Bc: the same counts, after the cut
    Output:
        the efficiency: passing peak events divided by all peak events
    '''
    # efficiency = (Nc - tau*Bc) / (N - tau*B)
    return (Nc - tau * Bc) / (N - tau * B)


# TPR at our threshold
N, B, Nc, Bc = count_events(THRESHOLD)
tpr = baseline_subtracted_efficiency(N, B, Nc, Bc)

# Monte Carlo error propagation: redraw the four counts that don't overlap
# (peak pass, peak fail, baseline pass, baseline fail) from a Poisson
# whose mean is the observed count, N_MC times each
peak_pass = rng.poisson(Nc, N_MC)
peak_fail = rng.poisson(N - Nc, N_MC)
base_pass = rng.poisson(Bc, N_MC)
base_fail = rng.poisson(B - Bc, N_MC)

# rebuild the totals (pass + fail) and recompute the TPR for every draw
tpr_mc = baseline_subtracted_efficiency(peak_pass + peak_fail, base_pass + base_fail, peak_pass, base_pass)

# middle 68% of the draws = the 1 sigma range
# (near 100% the spread is lopsided, so we keep this range as well as the std)
tpr_low, tpr_high = np.percentile(tpr_mc, [16, 84])

# binomial error for comparison: sqrt(eps * (1 - eps) / n), using the net peak count n = N - tau*B
# Note that it is 0 when eps = 1, which is why we use the Monte Carlo instead
n_net = N - tau * B
tpr_binomial_err = np.sqrt(max(tpr * (1 - tpr), 0) / n_net)

summary["threshold"] = THRESHOLD
summary["threshold_source"] = "standard default cut; score > threshold passes"
summary["counts_at_threshold"] = {"N": N, "B": B, "Nc": Nc, "Bc": Bc}
summary["tpr"] = {
    "value": round(float(tpr), 4),
    "mc_std": round(float(np.std(tpr_mc)), 4),
    "mc_68_interval": [round(float(tpr_low), 4), round(float(tpr_high), 4)],
    "binomial_err": round(float(tpr_binomial_err), 4),
    "net_peak_events": round(float(n_net), 1),
}

# TPR at every threshold from 0 to 0.99 (one axis of the ROC curve)
thresholds = np.arange(0.0, 1.0, 0.01)
tpr_curve = []
for t in thresholds:
    tpr_curve.append(baseline_subtracted_efficiency(*count_events(t)))
tpr_curve = np.array(tpr_curve)

# saved so step 3 can pair each TPR with its FPR for the ROC curve
summary["tpr_curve"] = {
    "thresholds": [round(float(t), 2) for t in thresholds],
    "tpr": [round(float(value), 4) for value in tpr_curve],
}

# TPR at a few other thresholds, for the table on the slides
summary["tpr_at_other_thresholds"] = {}
for t in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
    summary["tpr_at_other_thresholds"][str(t)] = round(float(baseline_subtracted_efficiency(*count_events(t))), 4)

# plot the TPR against the threshold, with our threshold and its error bar marked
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

# plot the 1592 keV peak before and after the cut, in 1 keV bins
plot_bins = np.arange(mu - 8 * sigma, mu + 8 * sigma + 1, 1)  # 1 keV bins, as in step 4
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(energy, bins=plot_bins, histtype="step", linewidth=1.2, label="A, all events")
ax.hist(energy[score > THRESHOLD], bins=plot_bins, histtype="step", linewidth=1.2,
        label=f"A, score > {THRESHOLD}")
# shade the peak window (orange) and the two baseline windows (grey)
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

# save the numbers
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
