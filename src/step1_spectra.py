"""Step 1: reconstructed energy spectra for A, B, C and Target.

Run from the repo root:
    python3 src/step1_spectra.py

Reads:
    midterm_predictions/waveform_classification/waveform_classification_predictions.npy  (score, row 0)
    midterm_predictions/energy_regression/energy_regression_predictions.npy              (energy, row 1)
    final_data/final_cohort_indices.npz                                                  (sample row numbers)

Writes:
    results/combined_predictions.npy     (2, 35000) array used by every later step
    results/step1/spectra_counts.png     section 1.5
    results/step1/spectra_normalized.png section 1.6
    results/step1/peak_zooms.png         section 1.7
    results/step1/summary.json           numbers quoted in LOCAL_FINAL_PROJECT_PLAN.md

Section numbers (1.1, 1.2, ...) match LOCAL_FINAL_PROJECT_PLAN.md.
"""
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np

from data import (CLASSIFICATION_FILE, COHORT_FILE, COMBINED_FILE,
                  REGRESSION_FILE, RESULTS, SAMPLE_NAMES)

OUT = RESULTS / "step1"
OUT.mkdir(parents=True, exist_ok=True)

# Known gamma lines to mark on the plots (keV)
KNOWN_LINES = [583, 1592, 2039, 2103, 2614]
PEAKS_TO_ZOOM = [1592, 2103, 2614]

summary = {}

# ---------------------------------------------------------------------------
# 1.1 Combine the score row and the energy row
# ---------------------------------------------------------------------------
classification = np.load(CLASSIFICATION_FILE)  # shape (2, 35000)
regression = np.load(REGRESSION_FILE)          # shape (2, 35000)

score = classification[0]   # row 0 of the classification submission
energy = regression[1]      # row 1 of the regression submission

# The regression file's score row is a placeholder (every value is 0.5).
# If this fails, the two files have been swapped.
assert np.all(regression[0] == 0.5), "regression file score row should be all 0.5"
assert score.shape == (35000,) and energy.shape == (35000,)

combined = np.zeros((2, 35000))
combined[0] = score
combined[1] = energy
np.save(COMBINED_FILE, combined)

# ---------------------------------------------------------------------------
# 1.2 Split into A, B, C and Target with the cohort indices
# ---------------------------------------------------------------------------
cohort = np.load(COHORT_FILE)

energies = {}
for name in SAMPLE_NAMES:
    energies[name] = energy[cohort[name]]

# Check that no event belongs to two samples (disjoint sets, Lecture2 p. 4)
n_shared = 0
for i in range(len(SAMPLE_NAMES)):
    for j in range(i + 1, len(SAMPLE_NAMES)):
        shared = np.intersect1d(cohort[SAMPLE_NAMES[i]], cohort[SAMPLE_NAMES[j]])
        n_shared = n_shared + len(shared)

summary["sample_sizes"] = {name: int(len(energies[name])) for name in SAMPLE_NAMES}
summary["events_in_two_samples"] = int(n_shared)

# ---------------------------------------------------------------------------
# 1.3 Data-quality checks on the energy row
# ---------------------------------------------------------------------------
second_energy = classification[1]  # energy row from the other submission (cross-check)
difference = np.abs(energy - second_energy)

summary["quality"] = {
    "non_finite": int(np.sum(~np.isfinite(energy))),
    "negative": int(np.sum(energy < 0)),
    "min_keV": round(float(np.min(energy)), 1),
    "max_keV": round(float(np.max(energy)), 1),
    "correlation_with_second_energy_row": round(float(np.corrcoef(energy, second_energy)[0, 1]), 5),
    "median_abs_difference_keV": round(float(np.median(difference)), 2),
}

# ---------------------------------------------------------------------------
# 1.4 Choose the binning
# ---------------------------------------------------------------------------
FULL_BIN_WIDTH = 5   # keV, for the full spectrum
OVERLAY_BIN_WIDTH = 20  # keV, coarser so four overlaid shapes stay readable
ZOOM_BIN_WIDTH = 1   # keV, for the peak zooms (narrower than the resolution)
ZOOM_HALF_RANGE = 30  # keV on each side of a peak

full_bins = np.arange(0, 3300 + FULL_BIN_WIDTH, FULL_BIN_WIDTH)
full_centers = (full_bins[:-1] + full_bins[1:]) / 2

# ---------------------------------------------------------------------------
# 1.5 Raw-count spectra with Poisson error bars
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

for ax, name in zip(axes, SAMPLE_NAMES):
    counts, _ = np.histogram(energies[name], bins=full_bins)
    errors = np.sqrt(counts)  # Poisson uncertainty on a count, Lecture6 p. 6

    ax.step(full_bins[:-1], counts, where="post", linewidth=0.8)
    ax.errorbar(full_centers, counts, yerr=errors, fmt="none", linewidth=0.5, alpha=0.5)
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

# ---------------------------------------------------------------------------
# 1.6 Normalized overlay: each histogram scaled to unit area is a binned PDF
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 1.7 Zoom on the peaks and make a rough background-subtracted count
# ---------------------------------------------------------------------------
# Peak window: |E - peak| <= 8 keV          (width 16 keV)
# Sidebands:   15 <= |E - peak| <= 30 keV   (two bands, total width 30 keV)
# tau = peak window width / sideband width, so tau * B estimates the background
# inside the peak window (Lecture5 pp. 7-9; HW3 Problem 1 Part 3).
PEAK_HALF_WIDTH = 8
SIDEBAND_INNER = 15
SIDEBAND_OUTER = 30
tau = (2 * PEAK_HALF_WIDTH) / (2 * (SIDEBAND_OUTER - SIDEBAND_INNER))

summary["peak_counts"] = {}
fig, axes = plt.subplots(4, 3, figsize=(13, 10))

for col, peak in enumerate(PEAKS_TO_ZOOM):
    zoom_bins = np.arange(peak - ZOOM_HALF_RANGE, peak + ZOOM_HALF_RANGE + ZOOM_BIN_WIDTH, ZOOM_BIN_WIDTH)

    for row, name in enumerate(SAMPLE_NAMES):
        e = energies[name]
        distance = np.abs(e - peak)

        N = np.sum(distance <= PEAK_HALF_WIDTH)                                    # peak window
        B = np.sum((distance >= SIDEBAND_INNER) & (distance <= SIDEBAND_OUTER))    # sidebands
        net = N - tau * B
        net_error = np.sqrt(N + tau**2 * B)  # independent Poisson counts, Lecture6 p. 24

        in_window = e[distance <= PEAK_HALF_WIDTH]
        median_in_window = float(np.median(in_window)) if len(in_window) > 0 else None

        summary["peak_counts"].setdefault(name, {})[str(peak)] = {
            "N_window": int(N),
            "B_sidebands": int(B),
            "net": round(float(net), 1),
            "net_error": round(float(net_error), 1),
            "median_keV": None if median_in_window is None else round(median_in_window, 2),
        }

        counts, _ = np.histogram(e, bins=zoom_bins)
        ax = axes[row, col]
        ax.step(zoom_bins[:-1], counts, where="post", linewidth=0.9)
        ax.axvline(peak, linestyle=":", color="gray")
        ax.axvspan(peak - PEAK_HALF_WIDTH, peak + PEAK_HALF_WIDTH, color="C1", alpha=0.15)
        if row == 0:
            ax.set_title(f"{peak} keV (shaded: ±{PEAK_HALF_WIDTH} keV window)", fontsize=10)
        if col == 0:
            ax.set_ylabel(f"{name}\ncounts / keV")
        if row == 3:
            ax.set_xlabel("Reconstructed energy [keV]")

fig.tight_layout()
fig.savefig(OUT / "peak_zooms.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 1.8 Where each sample's events fall, and how many are near 2039 keV
# ---------------------------------------------------------------------------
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

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
