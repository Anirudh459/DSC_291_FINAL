'''
Step 1: combine our two midterm predictions and plot the energy spectra of
samples A, B, C and Target.

We take the classifier score from our classification submission and the
predicted energy from our regression submission, put them in one array, and
split the events into the four samples. Then we check the energies and draw
the spectra.

How to run it (from the repo root):
    python3 src/step1_spectra.py

Input files:
    midterm_predictions/waveform_classification/waveform_classification_predictions.npy  our classifier score (row 0)
    midterm_predictions/energy_regression/energy_regression_predictions.npy              our predicted energy (row 1)
    final_data/final_cohort_indices.npz                                                  which events belong to each sample

Output files:
    results/combined_predictions.npy     score and energy of all 35,000 events (used by every later step)
    results/step1/spectra_counts.png     the four spectra in raw counts, with error bars
    results/step1/spectra_normalized.png the four spectra scaled to unit area, on one plot
    results/step1/peak_zooms.png         close-ups of the 1592, 2103 and 2614 keV peaks
    results/step1/summary.json           sample sizes, energy checks and peak counts
'''
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np

from data import (CLASSIFICATION_FILE, COHORT_FILE, COMBINED_FILE,
                  REGRESSION_FILE, RESULTS, SAMPLE_NAMES)

OUT = RESULTS / "step1"
OUT.mkdir(parents=True, exist_ok=True)

# known gamma lines to mark on the plots (keV)
KNOWN_LINES = [583, 1592, 2039, 2103, 2614]
# peaks to show close up
PEAKS_TO_ZOOM = [1592, 2103, 2614]

summary = {}

# each submission file has 2 rows and 35,000 columns (one per event)
classification = np.load(CLASSIFICATION_FILE)  # shape (2, 35000)
regression = np.load(REGRESSION_FILE)          # shape (2, 35000)

# take the score from the classification file and the energy from the regression file
score = classification[0]   # row 0 of the classification submission
energy = regression[1]      # row 1 of the regression submission

# the regression file's score row is a placeholder (every value is 0.5)
# if this fails, the two files have been swapped
assert np.all(regression[0] == 0.5), "regression file score row should be all 0.5"
assert score.shape == (35000,) and energy.shape == (35000,)

# combined array: row 0 = score, row 1 = energy
combined = np.zeros((2, 35000))
combined[0] = score
combined[1] = energy
np.save(COMBINED_FILE, combined)

# split the energies into A, B, C and Target using the cohort file
cohort = np.load(COHORT_FILE)

energies = {}
for name in SAMPLE_NAMES:
    energies[name] = energy[cohort[name]]

# check that no event belongs to two samples: count events shared by each pair of samples
n_shared = 0
for i in range(len(SAMPLE_NAMES)):
    for j in range(i + 1, len(SAMPLE_NAMES)):
        shared = np.intersect1d(cohort[SAMPLE_NAMES[i]], cohort[SAMPLE_NAMES[j]])
        n_shared = n_shared + len(shared)

summary["sample_sizes"] = {name: int(len(energies[name])) for name in SAMPLE_NAMES}
summary["events_in_two_samples"] = int(n_shared)

# compare our energies with the energy row of the other submission, as a cross-check
second_energy = classification[1]  # energy row from the other submission (cross-check)
difference = np.abs(energy - second_energy)

# data-quality checks: missing (not finite) or negative energies, range, and agreement with the second row
summary["quality"] = {
    "non_finite": int(np.sum(~np.isfinite(energy))),
    "negative": int(np.sum(energy < 0)),
    "min_keV": round(float(np.min(energy)), 1),
    "max_keV": round(float(np.max(energy)), 1),
    "correlation_with_second_energy_row": round(float(np.corrcoef(energy, second_energy)[0, 1]), 5),
    "median_abs_difference_keV": round(float(np.median(difference)), 2),
}

# bin widths for the different plots
FULL_BIN_WIDTH = 5   # keV, for the full spectrum
OVERLAY_BIN_WIDTH = 20  # keV, coarser so four overlaid shapes stay readable
ZOOM_BIN_WIDTH = 1   # keV, for the peak zooms (narrower than the resolution)
ZOOM_HALF_RANGE = 30  # keV on each side of a peak

# bin edges from 0 to 3300 keV, and the bin centres
full_bins = np.arange(0, 3300 + FULL_BIN_WIDTH, FULL_BIN_WIDTH)
full_centers = (full_bins[:-1] + full_bins[1:]) / 2

# plot 1: each sample's spectrum in raw counts, one panel per sample
fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

for ax, name in zip(axes, SAMPLE_NAMES):
    # histogram the energies; the error on a count N is sqrt(N)
    counts, _ = np.histogram(energies[name], bins=full_bins)
    errors = np.sqrt(counts)  # Poisson uncertainty on a count

    ax.step(full_bins[:-1], counts, where="post", linewidth=0.8)
    ax.errorbar(full_centers, counts, yerr=errors, fmt="none", linewidth=0.5, alpha=0.5)
    # dotted lines at the known gamma lines
    for line in KNOWN_LINES:
        ax.axvline(line, linestyle=":", color="gray", linewidth=0.8)

    ax.set_yscale("log")
    ax.set_ylabel(f"counts / {FULL_BIN_WIDTH} keV")
    ax.set_title(f"{name}  (N = {len(energies[name])})", loc="left")

axes[0].set_title("dotted lines: 583, 1592, 2039, 2103, 2614 keV", loc="right", fontsize=9)
axes[-1].set_xlabel("Reconstructed energy [keV]")
fig.tight_layout()
fig.savefig(OUT / "spectra_counts.png", dpi=150)
plt.close(fig)

# plot 2: all four spectra on one plot, each scaled to unit area (density=True),
# so each histogram is a binned PDF and the shapes can be compared
fig, ax = plt.subplots(figsize=(11, 5))
overlay_bins = np.arange(0, 3300 + OVERLAY_BIN_WIDTH, OVERLAY_BIN_WIDTH)

for name in SAMPLE_NAMES:
    ax.hist(energies[name], bins=overlay_bins, density=True, histtype="step", linewidth=1.2, label=name)
for line in KNOWN_LINES:
    ax.axvline(line, linestyle=":", color="gray", linewidth=0.8)

ax.set_yscale("log")
ax.set_xlabel("Reconstructed energy [keV]")
ax.set_ylabel("probability density [1/keV]")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "spectra_normalized.png", dpi=150)
plt.close(fig)

# plot 3: close-ups of the peaks, plus a rough count of each peak's events
# peak window: |E - peak| <= 8 keV          (width 16 keV)
# sidebands:   15 <= |E - peak| <= 30 keV   (two bands, total width 30 keV)
# tau = peak window width / sideband width, so tau * B estimates the background
# events inside the peak window
PEAK_HALF_WIDTH = 8
SIDEBAND_INNER = 15
SIDEBAND_OUTER = 30
tau = (2 * PEAK_HALF_WIDTH) / (2 * (SIDEBAND_OUTER - SIDEBAND_INNER))

summary["peak_counts"] = {}
fig, axes = plt.subplots(4, 3, figsize=(13, 10))

# one column per peak, one row per sample
for col, peak in enumerate(PEAKS_TO_ZOOM):
    zoom_bins = np.arange(peak - ZOOM_HALF_RANGE, peak + ZOOM_HALF_RANGE + ZOOM_BIN_WIDTH, ZOOM_BIN_WIDTH)

    for row, name in enumerate(SAMPLE_NAMES):
        e = energies[name]
        distance = np.abs(e - peak)

        # count events in the peak window (N) and the sidebands (B)
        N = np.sum(distance <= PEAK_HALF_WIDTH)                                    # peak window
        B = np.sum((distance >= SIDEBAND_INNER) & (distance <= SIDEBAND_OUTER))    # sidebands
        # net peak events = N - tau * B, with error sqrt(N + tau^2 * B)
        net = N - tau * B
        net_error = np.sqrt(N + tau**2 * B)  # independent Poisson counts

        # median energy in the window, a rough check of where the peak sits
        in_window = e[distance <= PEAK_HALF_WIDTH]
        median_in_window = float(np.median(in_window)) if len(in_window) > 0 else None

        summary["peak_counts"].setdefault(name, {})[str(peak)] = {
            "N_window": int(N),
            "B_sidebands": int(B),
            "net": round(float(net), 1),
            "net_error": round(float(net_error), 1),
            "median_keV": None if median_in_window is None else round(median_in_window, 2),
        }

        # draw the close-up, with the peak window shaded
        counts, _ = np.histogram(e, bins=zoom_bins)
        ax = axes[row, col]
        ax.step(zoom_bins[:-1], counts, where="post", linewidth=0.9)
        ax.axvline(peak, linestyle=":", color="gray")
        ax.axvspan(peak - PEAK_HALF_WIDTH, peak + PEAK_HALF_WIDTH, color="C1", alpha=0.15)
        # labels only on the outer panels
        if row == 0:
            ax.set_title(f"{peak} keV (shaded: ±{PEAK_HALF_WIDTH} keV window)", fontsize=10)
        if col == 0:
            ax.set_ylabel(f"{name}\ncounts / keV")
        if row == 3:
            ax.set_xlabel("Reconstructed energy [keV]")

fig.tight_layout()
fig.savefig(OUT / "peak_zooms.png", dpi=150)
plt.close(fig)

# fraction of each sample's events in four energy ranges, and how many lie within 10 keV of 2039 keV
summary["energy_fractions"] = {}
for name in SAMPLE_NAMES:
    e = energies[name]
    summary["energy_fractions"][name] = {
        "below_1000": round(float(np.mean(e < 1000)), 3),
        "1000_to_2000": round(float(np.mean((e >= 1000) & (e < 2000))), 3),
        "2000_to_2700": round(float(np.mean((e >= 2000) & (e < 2700))), 3),
        "above_2700": round(float(np.mean(e >= 2700)), 3),
        "within_10keV_of_2039": int(np.sum(np.abs(e - 2039) <= 10)),
    }

# save the numbers
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
