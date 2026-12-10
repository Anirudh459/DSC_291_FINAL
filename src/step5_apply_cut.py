'''
Step 5: apply the score cut to every sample and build the energy PDFs.

We keep only the events whose classifier score is above the cut, and
histogram the energy of the events that pass, in 20 keV bins from -40 to
3260 keV.
    For A, B and C, this histogram (divided by the number of passing events)
    is the PDF of that background.
    For Target, it is the histogram that step 6 fits.
    The signal PDF is the Gaussian at 2039 keV from step 4. The fraction of it
    in each bin is g_i = CDF(right edge) - CDF(left edge).
We also keep how many events each sample had before the cut. Step 6 needs it,
because the expected number of Target events from background X in bin i is
    theta_X * (events of X passing in bin i) / (all events of X)
where theta_X counts events before the cut.
Target is only histogrammed here; nothing is fitted, so the analysis stays blind.

How to run it (from the repo root, after steps 1, 2-3 and 4):
    python3 src/step5_apply_cut.py
or, to choose the cut yourself:
    python3 src/step5_apply_cut.py --threshold 0.87

Input files:
    results/combined_predictions.npy     our classifier score and predicted energy for every event
    final_data/final_cohort_indices.npz  which events belong to samples A, B, C and Target
    results/step4/summary.json           the centre and width of the 2039 keV signal peak
    the score cut comes from the first of these that works:
        1. --threshold on the command line
        2. results/step2_3/summary.json, results/step2/summary.json or results/step3/summary.json,
           if they hold exactly one number whose name contains "threshold" or "cut"

Output files (in results/step5/):
    binned_pdfs.npz     the bin edges, the passing-event counts of A, B, C and Target, the
                        signal PDF in each bin, and how many events each sample had before the cut
    summary.json        how many events pass the cut in every sample
    step5_pdfs.png      the PDFs after the cut, and Target with the signal shape
'''
import argparse
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from data import RESULTS, load_samples

OUT = RESULTS / "step5"
OUT.mkdir(parents=True, exist_ok=True)

BIN_WIDTH = 20                   # keV
ENERGY_RANGE = (-40, 3260)       # keV, covers every reconstructed energy

# optional --threshold on the command line
parser = argparse.ArgumentParser()
parser.add_argument("--threshold", type=float, default=None,
                    help="score cut from steps 2-3 (otherwise it is looked up in the step 2-3 summary.json files)")
args = parser.parse_args()


def find_threshold_in(node, path=""):
    '''
    Search a loaded JSON file for anything that looks like the score cut: a
    number between 0 and 1 whose name contains "threshold" or "cut". It looks
    inside every dictionary and list, however deep.

    Input:
        node: the loaded JSON (a dictionary, list or single value)
        path: where we are in the file so far (used to label what we find)
    Output:
        a list of (where it was found, value) pairs
    '''
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            where = f"{path}/{key}"
            # a number between 0 and 1 (not True/False) whose name mentions threshold or cut
            if (("threshold" in key.lower()) or ("cut" in key.lower())) and isinstance(value, (int, float)) \
                    and not isinstance(value, bool) and 0 < value < 1:
                found.append((where, float(value)))
            # look inside this value too
            found += find_threshold_in(value, where)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found += find_threshold_in(value, f"{path}[{i}]")
    return found


def look_up_threshold():
    '''
    Find the score cut in the step 2-3 results. If there is no cut, or more
    than one different value, stop and ask for --threshold instead.

    Input:
        none (reads the step 2-3 summary.json files)
    Output:
        the score cut
    '''
    # collect every candidate from the step 2-3 summary files that exist
    candidates = []
    for folder in ["step2_3", "step2", "step3"]:
        file = RESULTS / folder / "summary.json"
        if file.exists():
            with open(file) as f:
                candidates += [(f"{file.relative_to(RESULTS.parent)}:{where}", value)
                               for where, value in find_threshold_in(json.load(f))]
    # use it only if every candidate has the same value
    if len({value for _, value in candidates}) == 1:
        source, value = candidates[0]
        print(f"Score cut {value} taken from {source}")
        return value
    message = "Could not tell which score cut to use. "
    if candidates:
        message += "Found: " + "; ".join(f"{source} = {value}" for source, value in candidates) + ". "
    raise SystemExit(message + "Run again with  --threshold <value>  (the cut chosen in steps 2-3).")


# the score cut, the samples, and the signal peak's centre and width from step 4
threshold = args.threshold if args.threshold is not None else look_up_threshold()
samples = load_samples()
with open(RESULTS / "step4" / "summary.json") as f:
    signal = json.load(f)["signal_pdf"]
mu, sigma = signal["mu_2039_keV"], signal["sigma_2039_keV"]

# 20 keV bin edges and centres
edges = np.arange(ENERGY_RANGE[0], ENERGY_RANGE[1] + BIN_WIDTH / 2, BIN_WIDTH)
centers = (edges[:-1] + edges[1:]) / 2

# apply the cut to every sample and histogram the energies of the events that pass
passing_counts = {}
summary = {"score_threshold": threshold, "bin_width_keV": BIN_WIDTH, "n_bins": int(len(centers)),
           "samples": {}}
for name, (score, energy) in samples.items():
    passes = score > threshold
    passing_counts[name] = np.histogram(energy[passes], bins=edges)[0]
    summary["samples"][name] = {"events_total": int(len(score)), "events_pass": int(passes.sum()),
                                "pass_fraction": round(float(passes.mean()), 5)}

# PDFs of A, B and C: passing counts per bin / all passing events / bin width, so the area is 1
pdf = {name: passing_counts[name] / passing_counts[name].sum() / BIN_WIDTH for name in ["A", "B", "C"]}  # 1/keV
# signal PDF: fraction of the 2039 keV Gaussian in each bin = CDF(right edge) - CDF(left edge)
signal_per_bin = norm.cdf(edges[1:], mu, sigma) - norm.cdf(edges[:-1], mu, sigma)  # fraction of signal in each bin
summary["signal_pdf"] = {"mu_keV": mu, "sigma_keV": sigma,
                         "fraction_inside_range": round(float(signal_per_bin.sum()), 6)}

# save everything step 6 needs, including each sample's number of events before the cut
np.savez(OUT / "binned_pdfs.npz", edges=edges, centers=centers,
         A=passing_counts["A"], B=passing_counts["B"], C=passing_counts["C"], Target=passing_counts["Target"],
         signal_per_bin=signal_per_bin,
         n_total_A=len(samples["A"][0]), n_total_B=len(samples["B"][0]), n_total_C=len(samples["C"][0]),
         threshold=threshold)
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# left plot: the PDFs of A, B and C after the cut, on a log scale
fig, (ax_pdf, ax_target) = plt.subplots(1, 2, figsize=(13, 4.8))
for name, color in zip(["A", "B", "C"], ["C0", "C2", "C1"]):
    ax_pdf.stairs(pdf[name], edges, color=color, label=f"{name} ({summary['samples'][name]['events_pass']} events pass)")
ax_pdf.set_yscale("log")
ax_pdf.set_xlabel("Reconstructed energy [keV]")
ax_pdf.set_ylabel("PDF [1/keV]")
ax_pdf.set_title(f"PDFs after the score cut ({threshold})")
ax_pdf.legend(fontsize=8)

# right plot: Target after the cut near 2039 keV, with the shape that 10 signal events would make
target = passing_counts["Target"]
ax_target.errorbar(centers, target, np.sqrt(target), fmt="k.",
                   label=f"Target ({summary['samples']['Target']['events_pass']} events pass)")
ax_target.stairs(10 * signal_per_bin, edges, color="r", label=f"signal PDF, 10 events (mu = {mu}, sigma = {sigma})")
ax_target.set_xlim(1700, 2500)
inside = (centers >= 1700) & (centers <= 2500)   # scale y to this region, not to the low-energy peaks
ax_target.set_ylim(0, 1.4 * (target[inside] + np.sqrt(target[inside])).max())
ax_target.set_xlabel("Reconstructed energy [keV]")
ax_target.set_ylabel(f"events / {BIN_WIDTH} keV")
ax_target.set_title("Target after the cut, with the signal shape")
ax_target.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "step5_pdfs.png", dpi=150)
plt.close(fig)

print(json.dumps(summary, indent=2))
print(f"\nbinned_pdfs.npz, summary.json and step5_pdfs.png written to {OUT}")
