'''
Step 6: fit Target after the cut as a mix of A, B, C and a 2039 keV signal,
to find how many signal events (theta_NLDBD) it holds.

The model is in src/nldbd_fit.py. In short, the expected number of Target
events in bin i after the cut is
    nu_i = theta_A * n_A,i / N_A + theta_B * n_B,i / N_B + theta_C * n_C,i / N_C + theta_NLDBD * TPR * g_i
where
    theta_X   how many events of X are in Target BEFORE the cut (what we fit)
    n_X,i     events of sample X in bin i that pass the cut
    N_X       all events of sample X, passing or not, so n_X,i / N_X already includes the pass fraction
    g_i       fraction of the 2039 keV Gaussian signal in bin i (from steps 4 and 5)
How well the model matches Target is measured with a binned Poisson
likelihood, -ln L = sum_i [nu_i - n_i ln nu_i], plus Gaussian constraints that
keep theta_A near 1350 +- 100, theta_B near 770 +- 270 (the calibration
estimates), and the TPR near its step 2 value. theta_C and theta_NLDBD are
free, but can't go below 0.

The errors we quote:
    theta_NLDBD: the 68% interval from the profile likelihood (where -2 ln L
                 rises by 1 when everything else is refit)
    every parameter: the mean and spread of the Bayesian posterior, sampled with MCMC
How good the fit is: we compare the Poisson deviance of the real fit with that
of 300 fake Targets drawn from the best fit and refit (many bins hold 0-5
events, so a chi2 table would be wrong). The 90% upper limit is step 7.

How to run it (from the repo root, after steps 2-3, 4 and 5; takes about 30 seconds):
    python3 src/step6_fit.py
or, to give the true positive rate yourself:
    python3 src/step6_fit.py --tpr 0.90 --tpr-err 0.05

Input files:
    results/step5/binned_pdfs.npz   the binned A, B, C histograms, Target histogram and signal shape (from step 5)
    the true positive rate (TPR) and its error come from the first of these that works:
        1. --tpr and --tpr-err on the command line
        2. results/step2_3/summary.json, results/step2/summary.json or results/step3/summary.json
           (the step 2 layout {"tpr": {"value": .., "mc_std": ..}}, or any name with "tpr" plus an error)
    src/nldbd_fit.py (the fit model) must be in the same folder

Output files (in results/step6/):
    summary.json     the best-fit values, their errors, the significance and the goodness of fit
    step6_fit.png    the fit, the profile likelihood of theta_NLDBD, and the goodness-of-fit check
'''
import argparse
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np

import nldbd_fit as nf
from data import RESULTS

OUT = RESULTS / "step6"
OUT.mkdir(parents=True, exist_ok=True)

# optional --tpr and --tpr-err on the command line
parser = argparse.ArgumentParser()
parser.add_argument("--tpr", type=float, default=None, help="true positive rate at the chosen cut")
parser.add_argument("--tpr-err", type=float, default=None, help="its uncertainty")
args = parser.parse_args()


def error_from(block):
    '''
    Get the error on a rate from a block of a summary file, for example
    {"value": .., "mc_std": .., "mc_68_interval": [low, high]}.

    Input:
        block: a dictionary from a summary file
    Output:
        the error, or None if the block doesn't have one
    '''
    # use the first error-like entry it has
    for key in ["error", "err", "mc_std", "std"]:
        if isinstance(block.get(key), (int, float)):
            return float(block[key])
    # otherwise, half the width of the 68% interval
    interval = block.get("mc_68_interval")
    if isinstance(interval, list) and len(interval) == 2:
        return float(interval[1] - interval[0]) / 2
    return None


def find_tpr_in(node):
    '''
    Search a loaded JSON file for the TPR and its error. It understands
    {"tpr": {"value": 0.99, "mc_std": 0.02, ...}} (the step 2 file),
    {"tpr_fit": {"value": .., "error": ..}} and {"tpr": 0.99, "tpr_err": 0.02},
    and looks inside every dictionary and list, however deep.

    Input:
        node: the loaded JSON (a dictionary, list or single value)
    Output:
        (TPR, its error or None), or None if no TPR was found
    '''
    if isinstance(node, dict):
        for key, value in node.items():
            name = key.lower()
            # a name with "tpr" in it, but not the error, the TPR curve or the other-thresholds table
            if "tpr" in name and "err" not in name and "curve" not in name and "other" not in name:
                # layout {"tpr": 0.99, "tpr_err": 0.02}
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    error = next((v for k, v in node.items() if "tpr" in k.lower() and "err" in k.lower()
                                  and isinstance(v, (int, float))), None)
                    return float(value), (None if error is None else float(error))
                # layout {"tpr": {"value": .., "mc_std": ..}}
                if isinstance(value, dict) and isinstance(value.get("value"), (int, float)):
                    return float(value["value"]), error_from(value)
        # not found at this level: look inside each value
        for value in node.values():
            found = find_tpr_in(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = find_tpr_in(value)
            if found is not None:
                return found
    return None


def look_up_tpr():
    '''
    Find the TPR and its error in the step 2-3 results, or stop and ask for
    --tpr and --tpr-err instead.

    Input:
        none (reads the step 2-3 summary.json files)
    Output:
        the TPR and its error
    '''
    for folder in ["step2", "step2_3", "step3"]:
        file = RESULTS / folder / "summary.json"
        if file.exists():
            with open(file) as f:
                found = find_tpr_in(json.load(f))
            if found is not None and found[1] is not None:
                print(f"TPR = {found[0]} +- {found[1]} taken from {file.relative_to(RESULTS.parent)}")
                return found
    raise SystemExit("Could not find the TPR and its error in the step 2-3 summary files. "
                     "Run again with  --tpr <value> --tpr-err <error>.")


# the TPR and its error, from the command line or the step 2-3 files
tpr, tpr_err = (args.tpr, args.tpr_err) if args.tpr is not None and args.tpr_err is not None else look_up_tpr()
if tpr > 1.0:
    # a baseline-subtracted efficiency can come out above 1 by chance, but a true
    # efficiency can't. Use 1.0 and keep the error, so the fit isn't told the TPR is impossible
    print(f"Note: measured TPR {tpr:.3f} is above 1; using TPR = 1.0 +- {tpr_err:.3f} in the fit.")
    tpr = 1.0
if tpr_err < 0.005:
    # a tiny error would make the TPR constraint too stiff for the minimiser
    print(f"Note: TPR error {tpr_err} is very small; using 0.005 so the constraint stays well behaved.")
    tpr_err = 0.005
# build the model from the step 5 histograms
model = nf.Model.from_step5(RESULTS / "step5" / "binned_pdfs.npz", tpr, tpr_err)
threshold = float(np.load(RESULTS / "step5" / "binned_pdfs.npz")["threshold"])

# best fit, and the fit with the signal held at 0
best, best_value = nf.fit(model)
null_par, null_value = nf.fit(model, fixed_theta_N=0.0, start=best)
# q0 = how much worse "no signal" fits: 2 * (-ln L with no signal - smallest -ln L)
# its square root is the number of sigma the best fit is from 0
q0 = 2 * (null_value - best_value)
# 68% interval on theta_NLDBD from the profile likelihood
lower, upper = nf.profile_interval(model, best, best_value)

# errors on every parameter: sample the Bayesian posterior with MCMC
chain, acceptance = nf.metropolis(model, best)


def deviance(counts, expectation):
    '''
    The Poisson deviance, which plays the role of chi2 when counts are small:
        D = 2 * sum_i [nu_i - n_i + n_i ln(n_i / nu_i)]   (the n_i ln term is 0 when n_i = 0)

    Input:
        counts: observed counts in each bin
        expectation: expected counts in each bin
    Output:
        the deviance (smaller means a closer match)
    '''
    nu = np.maximum(expectation, 1e-9)
    terms = nu - counts
    nonzero = counts > 0
    terms[nonzero] += counts[nonzero] * np.log(counts[nonzero] / nu[nonzero])
    return 2 * np.sum(terms)


# goodness of fit: deviance of the real fit
expected_best = nf.expected(model, best)
observed_deviance = deviance(model.target, expected_best)
# 300 fake Targets: Poisson draws in each bin around the best fit, each one refit
rng = np.random.default_rng(6)
toy_deviances = []
for _ in range(300):
    toy = model.with_target(rng.poisson(expected_best).astype(float))
    toy_best, _ = nf.fit(toy, start=best, n_starts=1)
    toy_deviances.append(deviance(toy.target, nf.expected(toy, toy_best)))
toy_deviances = np.array(toy_deviances)
# p-value = fraction of fake Targets that fit worse than the real one
p_value = float(np.mean(toy_deviances >= observed_deviance))

# save the numbers
summary = {
    "inputs": {"score_threshold": threshold, "tpr": tpr, "tpr_error": tpr_err,
               "target_events_passing_cut": int(model.target.sum()), "n_bins": int(len(model.target)),
               "bin_width_keV": model.bin_width},
    "best_fit_before_cut": {name: round(float(v), 2) for name, v in zip(nf.NAMES, best)},
    "theta_NLDBD": {"best_fit": round(float(best[3]), 2),
                    "profile_68pc_interval": [round(lower, 2), round(upper, 2)],
                    "minus_two_delta_lnL_vs_zero": round(q0, 2),
                    "z_vs_zero": round(float(np.sqrt(max(q0, 0))), 2)},
    "posterior_mean_and_sd": {name: [round(float(chain[:, i].mean()), 2), round(float(chain[:, i].std()), 2)]
                              for i, name in enumerate(nf.NAMES)},
    "events_in_signal_peak_after_cut": round(float(best[3] * best[4]), 2),
    "sum_of_thetas": round(float(best[:4].sum()), 1),
    "goodness_of_fit": {"deviance": round(float(observed_deviance), 1),
                        "n_bins": int(len(model.target)),
                        "p_value_from_300_pseudo_datasets": round(p_value, 3)},
    "mcmc_acceptance": round(acceptance, 3),
}
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# each component's expected counts after the cut, for plotting
components = {"A": best[0] * model.template["A"] / model.n_total["A"],
              "B": best[1] * model.template["B"] / model.n_total["B"],
              "C": best[2] * model.template["C"] / model.n_total["C"],
              "NLDBD": best[3] * best[4] * model.signal}
colors = {"A": "C0", "B": "C2", "C": "C1", "NLDBD": "C4"}
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
# top row: Target with the total fit and each component, over the full range (left) and near 2039 keV (right)
for ax, xlim in [(axes[0, 0], (0, 3300)), (axes[0, 1], (1700, 2500))]:
    ax.errorbar(model.centers, model.target, np.sqrt(model.target), fmt="k.", label="Target (after cut)")
    ax.stairs(expected_best, model.edges, color="r", linewidth=1.5, label="total fit")
    for name, values in components.items():
        label = f"NLDBD (theta = {best[3]:.1f})" if name == "NLDBD" else f"theta_{name} = {best[['A', 'B', 'C'].index(name)]:.0f}"
        ax.stairs(values, model.edges, color=colors[name], linewidth=1, label=label)
    ax.set_xlim(*xlim)
    ax.axvline(2039, color="gray", linestyle=":")
    ax.set_xlabel("Reconstructed energy [keV]")
    ax.set_ylabel(f"events / {model.bin_width:.0f} keV")
axes[0, 0].set_yscale("log")
axes[0, 0].set_ylim(0.3, 1000)
axes[0, 0].legend(fontsize=8)
axes[0, 0].set_title("Template fit, full range")
# scale the right plot's y-axis to the 1700-2500 keV region
inside = (model.centers >= 1700) & (model.centers <= 2500)
axes[0, 1].set_ylim(0, 1.4 * (model.target[inside] + np.sqrt(model.target[inside])).max())
axes[0, 1].set_title("Template fit, around 2039 keV")

# bottom left: the profile likelihood q against theta_NLDBD, with the 68% interval shaded
grid = np.linspace(0, max(30.0, 2.2 * upper), 61)
axes[1, 0].plot(grid, [nf.q_profile(model, t, best, best_value) for t in grid])
axes[1, 0].axhline(1.0, color="gray", linestyle=":", label="1: 68% interval")
axes[1, 0].axvline(best[3], color="k", linestyle=":")
axes[1, 0].axvspan(lower, upper, color="C0", alpha=0.15)
axes[1, 0].set_ylim(0, 8)
axes[1, 0].set_xlabel("theta_NLDBD (counts before the cut)")
axes[1, 0].set_ylabel("-2 ln(L / L_max), other parameters profiled")
axes[1, 0].set_title(f"theta_NLDBD = {best[3]:.1f} (+{upper - best[3]:.1f} / -{best[3] - lower:.1f}), {np.sqrt(max(q0, 0)):.1f} sigma from 0")
axes[1, 0].legend(fontsize=8)

# bottom right: the deviances of the fake Targets, with the real one in red
axes[1, 1].hist(toy_deviances, bins=30, alpha=0.6, label="pseudo-datasets")
axes[1, 1].axvline(observed_deviance, color="r", label=f"data: {observed_deviance:.0f} (p = {p_value:.2f})")
axes[1, 1].set_xlabel("Poisson deviance of the fit")
axes[1, 1].set_ylabel("pseudo-datasets")
axes[1, 1].set_title("Goodness of fit")
axes[1, 1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "step6_fit.png", dpi=150)
plt.close(fig)

print(json.dumps(summary, indent=2))
print(f"\nsummary.json and step6_fit.png written to {OUT}")
