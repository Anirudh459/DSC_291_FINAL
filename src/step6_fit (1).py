"""Step 6: fit the PDFs to the Target histogram.

Run from the repo root (after steps 2-3, 4 and 5):
    python3 src/step6_fit.py                              # about 30 seconds
    python3 src/step6_fit.py --tpr 0.90 --tpr-err 0.05    # use your team's true positive rate

Reads:
    results/step5/binned_pdfs.npz   binned PDFs, Target histogram, signal PDF (from step5_apply_cut.py)
    the true positive rate (TPR) and its error, from the first of these that works:
        1. --tpr and --tpr-err on the command line
        2. results/step2_3/summary.json, results/step2/summary.json or results/step3/summary.json
           (the step 2 format {"tpr": {"value": .., "mc_std": ..}} or any key with "tpr" and an error key)
Needs src/nldbd_fit.py (the fit model) in the same folder.

Writes (results/step6/):
    summary.json     best-fit values, uncertainties, significance and goodness of fit
    step6_fit.png    the fit, the profile likelihood of theta_NLDBD, and the goodness-of-fit check

The model (details in src/nldbd_fit.py). The expected number of Target events in bin i after the cut is
    nu_i = theta_A * n_A,i / N_A + theta_B * n_B,i / N_B + theta_C * n_C,i / N_C + theta_NLDBD * TPR * g_i
  theta_X   events of component X in Target BEFORE the cut   (these are what we fit)
  n_X,i     events of sample X in bin i that pass the cut
  N_X       all events of sample X (pass + fail), so n_X,i / N_X already contains the pass fraction
  g_i       fraction of the 2039 keV Gaussian signal in bin i      (step 4 and step 5)
Fit statistic: binned Poisson likelihood, -ln L = sum_i [nu_i - n_i ln nu_i], plus
  * Gaussian constraints from the calibration estimates theta_A = 1350 +- 100 and theta_B = 770 +- 270
  * a Gaussian constraint on the TPR (value +- error from steps 2-3)
theta_C and theta_NLDBD are free (>= 0).

Quoted uncertainties:
  * theta_NLDBD: 68% interval from the profile likelihood (-2 ln L rises by 1 with the others refitted)
  * every parameter: mean and standard deviation of the Bayesian posterior (flat priors)
Goodness of fit: Poisson deviance of the best fit, compared with the deviance of 300 pseudo-datasets
drawn from the best fit and refitted (many bins hold 0-5 events, so a chi2 table would be wrong).
The upper limit on theta_NLDBD is step 7, not here.
"""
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

parser = argparse.ArgumentParser()
parser.add_argument("--tpr", type=float, default=None, help="true positive rate at the chosen cut")
parser.add_argument("--tpr-err", type=float, default=None, help="its uncertainty")
args = parser.parse_args()


def error_from(block):
    """Error on a rate from a dict such as {"value": .., "mc_std": .., "mc_68_interval": [lo, hi]}."""
    for key in ["error", "err", "mc_std", "std"]:
        if isinstance(block.get(key), (int, float)):
            return float(block[key])
    interval = block.get("mc_68_interval")
    if isinstance(interval, list) and len(interval) == 2:
        return float(interval[1] - interval[0]) / 2
    return None


def find_tpr_in(node):
    """Look through a JSON structure for the TPR and its error. Returns (tpr, error or None).

    Understands {"tpr": {"value": 0.99, "mc_std": 0.02, ...}} (the step 2 file),
    {"tpr_fit": {"value": .., "error": ..}} and {"tpr": 0.99, "tpr_err": 0.02}.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            name = key.lower()
            if "tpr" in name and "err" not in name and "curve" not in name and "other" not in name:
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    error = next((v for k, v in node.items() if "tpr" in k.lower() and "err" in k.lower()
                                  and isinstance(v, (int, float))), None)
                    return float(value), (None if error is None else float(error))
                if isinstance(value, dict) and isinstance(value.get("value"), (int, float)):
                    return float(value["value"]), error_from(value)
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


tpr, tpr_err = (args.tpr, args.tpr_err) if args.tpr is not None and args.tpr_err is not None else look_up_tpr()
if tpr > 1.0:
    # A baseline-subtracted efficiency can come out above 1 by statistical fluctuation, but a true
    # efficiency cannot. Use 1.0 and keep the error, so the fit is not told the TPR is impossible.
    print(f"Note: measured TPR {tpr:.3f} is above 1; using TPR = 1.0 +- {tpr_err:.3f} in the fit.")
    tpr = 1.0
if tpr_err < 0.005:
    print(f"Note: TPR error {tpr_err} is very small; using 0.005 so the constraint stays well behaved.")
    tpr_err = 0.005
model = nf.Model.from_step5(RESULTS / "step5" / "binned_pdfs.npz", tpr, tpr_err)
threshold = float(np.load(RESULTS / "step5" / "binned_pdfs.npz")["threshold"])

# ---------------------------------------------------------------------------
# 6.1 Best fit, and how much better it is than "no signal"
# ---------------------------------------------------------------------------
best, best_value = nf.fit(model)
null_par, null_value = nf.fit(model, fixed_theta_N=0.0, start=best)
q0 = 2 * (null_value - best_value)
lower, upper = nf.profile_interval(model, best, best_value)

# ---------------------------------------------------------------------------
# 6.2 Uncertainties on every parameter: Bayesian posterior (flat priors)
# ---------------------------------------------------------------------------
chain, acceptance = nf.metropolis(model, best)

# ---------------------------------------------------------------------------
# 6.3 Goodness of fit with pseudo-datasets
# ---------------------------------------------------------------------------
def deviance(counts, expectation):
    """2 * sum[nu - n + n ln(n / nu)]: the Poisson version of chi2 (the n ln term is 0 when n = 0)."""
    nu = np.maximum(expectation, 1e-9)
    terms = nu - counts
    nonzero = counts > 0
    terms[nonzero] += counts[nonzero] * np.log(counts[nonzero] / nu[nonzero])
    return 2 * np.sum(terms)


expected_best = nf.expected(model, best)
observed_deviance = deviance(model.target, expected_best)
rng = np.random.default_rng(6)
toy_deviances = []
for _ in range(300):
    toy = model.with_target(rng.poisson(expected_best).astype(float))
    toy_best, _ = nf.fit(toy, start=best, n_starts=1)
    toy_deviances.append(deviance(toy.target, nf.expected(toy, toy_best)))
toy_deviances = np.array(toy_deviances)
p_value = float(np.mean(toy_deviances >= observed_deviance))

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

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
components = {"A": best[0] * model.template["A"] / model.n_total["A"],
              "B": best[1] * model.template["B"] / model.n_total["B"],
              "C": best[2] * model.template["C"] / model.n_total["C"],
              "NLDBD": best[3] * best[4] * model.signal}
colors = {"A": "C0", "B": "C2", "C": "C1", "NLDBD": "C4"}
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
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
inside = (model.centers >= 1700) & (model.centers <= 2500)
axes[0, 1].set_ylim(0, 1.4 * (model.target[inside] + np.sqrt(model.target[inside])).max())
axes[0, 1].set_title("Template fit, around 2039 keV")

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
