"""Step 4: Gaussian signal PDF at 2039 keV from the calibration peaks.

Run from the repo root (after step 1):
    python3 src/step4_signal_pdf.py

Reads:
    results/combined_predictions.npy     (via load_samples() in src/data.py)
    final_data/final_cohort_indices.npz  (via load_samples())

Writes:
    results/step4/peak_fits.png                   section 4.2
    results/step4/calibration_and_resolution.png  sections 4.3-4.4
    results/step4/signal_pdf.png                  section 4.6
    results/step4/summary.json                    every number quoted in LOCAL_FINAL_PROJECT_PLAN.md,
                                                  including mu_2039, sigma_2039 (steps 5-8) and the
                                                  1592 / 2103 keV peak windows (steps 2-3)

Section numbers (4.1, 4.2, ...) match LOCAL_FINAL_PROJECT_PLAN.md.
Target is never used to fit anything here (blind analysis, Lecture6 p. 12).
"""
import json

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
from iminuit import Minuit
from scipy.stats import chi2, norm

from data import RESULTS, load_samples

OUT = RESULTS / "step4"
OUT.mkdir(parents=True, exist_ok=True)

Q_BB = 2039.0  # keV, where the NLDBD signal peak would be

samples = load_samples()
summary = {}

# ---------------------------------------------------------------------------
# 4.1 Choose the calibration peaks and which samples to fit them in
# ---------------------------------------------------------------------------
# True energies (keV) of the thorium-chain lines we can see in A, B and C.
# Only 1592 and 2103 keV are named in lecture (Lecture3 p. 18). The others are
# unlabeled spikes in the Lecture1 p. 21 spectrum; their energies come from
# thorium-chain decay tables (beyond the course material).
# The 511 keV annihilation line is left out: it is Doppler-broadened, so its
# width is not the detector/regressor resolution.
# 1592 and 2103 are the double- and single-escape peaks of the 2614 keV line:
#   2614.511 - 2 * 510.999 = 1592.513,   2614.511 - 510.999 = 2103.512
PEAKS = [
    # (name,      true energy, samples to pool)
    ("Pb212 239",  238.632, ["A", "B", "C"]),
    ("Tl208 583",  583.187, ["A", "B", "C"]),
    ("Bi212 727",  727.330, ["A", "B", "C"]),
    ("Tl208 861",  860.557, ["A", "B", "C"]),
    ("DEP 1592",  1592.513, ["A"]),   # only in A (step 1, section 1.7); same window step 2 uses
    ("SEP 2103",  2103.512, ["B"]),   # only in B; same window step 3 uses
    ("Tl208 2614", 2614.511, ["A", "B", "C"]),
]

FIT_HALF_WIDTH = 25   # keV on each side of the true energy
FIT_BIN_WIDTH = 1     # keV, narrower than every peak's sigma except the 239 keV line


def energies_of(sample_names):
    """Pool the energies of the listed samples into one array."""
    pieces = []
    for name in sample_names:
        score, energy = samples[name]
        pieces.append(energy)
    return np.concatenate(pieces)


# ---------------------------------------------------------------------------
# 4.2 Fit each peak: Gaussian + straight line, binned Poisson likelihood
# ---------------------------------------------------------------------------
def fit_peak(energy, true_energy, half_width):
    """Fit one peak. Returns a dict with the fitted values, errors and fit quality.

    Model for the expected count in bin i (Lecture8 p. 13, Lecture9 p. 3: peak + background):
        mu_i = S * [Gaussian CDF(right edge) - Gaussian CDF(left edge)]   (signal events in the bin)
             + (b0 + b1 * (center_i - true_energy)) * bin width           (linear background, as in HW3 P1 Part 2)
    Fit statistic: binned Poisson likelihood with Stirling's approximation (Lecture10 pp. 2-3)
        -2 ln L = 2 * sum_i [ mu_i - n_i + n_i * ln(n_i / mu_i) ]     (the n_i ln term is 0 when n_i = 0)
    We use this instead of a least-squares chi2 because many bins have 0-5 counts,
    where sqrt(n) errors are wrong (and undefined for n = 0).
    """
    edges = np.arange(true_energy - half_width, true_energy + half_width + FIT_BIN_WIDTH, FIT_BIN_WIDTH)
    counts, _ = np.histogram(energy, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2

    def expected_counts(S, mu, sigma, b0, b1):
        signal = S * (norm.cdf(edges[1:], mu, sigma) - norm.cdf(edges[:-1], mu, sigma))
        background = (b0 + b1 * (centers - true_energy)) * FIT_BIN_WIDTH
        return signal + background

    def minus_two_log_likelihood(S, mu, sigma, b0, b1):
        expected = expected_counts(S, mu, sigma, b0, b1)
        if np.any(expected <= 0):
            return 1e12  # a negative expected count is impossible; push the fit away
        terms = expected - counts
        nonzero = counts > 0
        terms[nonzero] = terms[nonzero] + counts[nonzero] * np.log(counts[nonzero] / expected[nonzero])
        return 2 * np.sum(terms)

    # Starting values: background from the median bin, signal = what is left over
    b0_start = np.median(counts) / FIT_BIN_WIDTH
    S_start = max(np.sum(counts) - b0_start * len(counts) * FIT_BIN_WIDTH, 10)

    m = Minuit(minus_two_log_likelihood, S=S_start, mu=true_energy, sigma=3.0, b0=b0_start, b1=0.0)
    m.errordef = Minuit.LEAST_SQUARES  # -2 ln L changes by 1 at one standard deviation
    m.limits["S"] = (0, None)
    m.limits["sigma"] = (0.3, 15)
    m.migrad()   # gradient-based minimization (Lecture10 p. 16)
    m.hesse()    # errors from the inverse Hessian (Lecture8 p. 5)

    n_dof = len(counts) - 5  # bins minus fitted parameters
    return {
        "S": m.values["S"], "S_err": m.errors["S"],
        "mu": m.values["mu"], "mu_err": m.errors["mu"],
        "sigma": m.values["sigma"], "sigma_err": m.errors["sigma"],
        "b0": m.values["b0"], "b1": m.values["b1"],
        "fit_statistic": m.fval, "n_dof": n_dof,
        "p_value": chi2.sf(m.fval, n_dof),  # goodness of fit, Lecture8 p. 10
        "valid": m.valid,
        "edges": edges, "counts": counts, "expected": expected_counts(*m.values),
    }


fits = {}
for name, true_energy, pool in PEAKS:
    fits[name] = fit_peak(energies_of(pool), true_energy, FIT_HALF_WIDTH)
    assert fits[name]["valid"], f"fit for {name} did not converge"

summary["peak_fits"] = {}
for name, true_energy, pool in PEAKS:
    f = fits[name]
    summary["peak_fits"][name] = {
        "true_keV": true_energy,
        "samples": "+".join(pool),
        "S": round(f["S"], 1), "S_err": round(f["S_err"], 1),
        "mu_keV": round(f["mu"], 3), "mu_err": round(f["mu_err"], 3),
        "mu_minus_true_keV": round(f["mu"] - true_energy, 3),
        "sigma_keV": round(f["sigma"], 3), "sigma_err": round(f["sigma_err"], 3),
        "fit_statistic": round(f["fit_statistic"], 1), "n_dof": f["n_dof"],
        "p_value": round(f["p_value"], 4),
    }

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (name, true_energy, pool) in zip(axes.flat, PEAKS):
    f = fits[name]
    centers = (f["edges"][:-1] + f["edges"][1:]) / 2
    ax.errorbar(centers, f["counts"], yerr=np.sqrt(f["counts"]), fmt=".", markersize=3, label="data")
    ax.plot(centers, f["expected"], "r-", label="fit")
    ax.axvline(true_energy, linestyle=":", color="gray")
    ax.set_title(f"{name} keV ({'+'.join(pool)})\n"
                 f"mu = {f['mu']:.2f} ± {f['mu_err']:.2f}, sigma = {f['sigma']:.2f} ± {f['sigma_err']:.2f}",
                 fontsize=9)
    ax.set_xlabel("Reconstructed energy [keV]")
    ax.set_ylabel(f"counts / {FIT_BIN_WIDTH} keV")
axes.flat[0].legend(fontsize=8)
axes.flat[-1].axis("off")
fig.tight_layout()
fig.savefig(OUT / "peak_fits.png", dpi=150)
plt.close(fig)

# Arrays for the curve fits below
true_energies = np.array([true_energy for name, true_energy, pool in PEAKS])
mu_values = np.array([fits[name]["mu"] for name, true_energy, pool in PEAKS])
mu_errors = np.array([fits[name]["mu_err"] for name, true_energy, pool in PEAKS])
sigma_values = np.array([fits[name]["sigma"] for name, true_energy, pool in PEAKS])
sigma_errors = np.array([fits[name]["sigma_err"] for name, true_energy, pool in PEAKS])


def least_squares_fit(model, x, y, y_err, start):
    """Least-squares chi2 fit with iMinuit (Lecture8 p. 4; HW2 P1 Part 3).

    chi2 = sum_i (y_i - model(x_i))^2 / y_err_i^2
    Returns the Minuit object; .covariance is the inverse Hessian (Lecture8 p. 5).
    """
    def chi_square(*params):
        return np.sum((y - model(x, *params)) ** 2 / y_err ** 2)

    m = Minuit(chi_square, *start, name=[f"p{i}" for i in range(len(start))])
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad()
    m.hesse()
    return m


def value_and_error_at(model, m, x0):
    """Evaluate model at x0 and propagate the fit covariance (Lecture6 pp. 21-23).

    sigma_y^2 = sum_ij (dy/dp_i) (dy/dp_j) V_ij, with derivatives taken numerically.
    """
    params = np.array(m.values)
    covariance = np.array(m.covariance)
    y0 = model(x0, *params)
    gradient = np.zeros(len(params))
    for i in range(len(params)):
        step = 1e-6 * max(abs(params[i]), 1.0)
        shifted = params.copy()
        shifted[i] = shifted[i] + step
        gradient[i] = (model(x0, *shifted) - y0) / step
    variance = gradient @ covariance @ gradient
    return float(y0), float(np.sqrt(variance))


# ---------------------------------------------------------------------------
# 4.3 Energy scale: where does a true 2039 keV event land?
# ---------------------------------------------------------------------------
# Fit the offset (mu_fit - E_true) with a straight line in E_true.
def offset_line(E, p0, p1):
    return p0 + p1 * (E - Q_BB)  # centered at 2039 so p0 is the offset at 2039 directly


offset_fit = least_squares_fit(offset_line, true_energies, mu_values - true_energies, mu_errors, [0.0, 0.0])
offset_2039, offset_2039_err = value_and_error_at(offset_line, offset_fit, Q_BB)
mu_2039 = Q_BB + offset_2039
mu_2039_err = offset_2039_err

n_dof_offset = len(PEAKS) - 2
summary["energy_scale"] = {
    "model": "mu_fit - E_true = p0 + p1 * (E_true - 2039)",
    "p0_keV": round(offset_fit.values["p0"], 3), "p0_err": round(offset_fit.errors["p0"], 3),
    "p1": round(offset_fit.values["p1"], 6), "p1_err": round(offset_fit.errors["p1"], 6),
    "chi2": round(offset_fit.fval, 2), "n_dof": n_dof_offset,
    "p_value": round(chi2.sf(offset_fit.fval, n_dof_offset), 4),
}


# ---------------------------------------------------------------------------
# 4.4 Resolution: how wide is a peak at 2039 keV?
# ---------------------------------------------------------------------------
# Two common shapes for sigma(E). We fit both and compare them by chi2.
def sigma_linear(E, a, b):
    return a + b * E


def sigma_sqrt(E, a, b):
    # standard germanium form: noise term a plus a statistical term growing like E
    return np.sqrt(np.abs(a + b * E))


resolution_fits = {
    "linear": least_squares_fit(sigma_linear, true_energies, sigma_values, sigma_errors, [0.5, 0.002]),
    "sqrt": least_squares_fit(sigma_sqrt, true_energies, sigma_values, sigma_errors, [1.0, 0.01]),
}
resolution_models = {"linear": sigma_linear, "sqrt": sigma_sqrt}

n_dof_resolution = len(PEAKS) - 2
summary["resolution"] = {}
for model_name in ["linear", "sqrt"]:
    m = resolution_fits[model_name]
    value, error = value_and_error_at(resolution_models[model_name], m, Q_BB)
    summary["resolution"][model_name] = {
        "a": round(m.values["p0"], 5), "b": round(m.values["p1"], 6),
        "chi2": round(m.fval, 2), "n_dof": n_dof_resolution,
        "p_value": round(chi2.sf(m.fval, n_dof_resolution), 4),
        "sigma_2039_keV": round(value, 3), "sigma_2039_err": round(error, 3),
    }

# Use the model with the smaller chi2 (same number of parameters, so chi2 compares them directly)
if resolution_fits["linear"].fval <= resolution_fits["sqrt"].fval:
    chosen_resolution = "linear"
else:
    chosen_resolution = "sqrt"
sigma_2039, sigma_2039_err = value_and_error_at(resolution_models[chosen_resolution],
                                                resolution_fits[chosen_resolution], Q_BB)
summary["resolution"]["chosen"] = chosen_resolution

fig, (ax_scale, ax_res) = plt.subplots(1, 2, figsize=(13, 5))
E_grid = np.linspace(200, 2800, 300)  # start at 200 keV: below the lowest peak the curves are not constrained

ax_scale.errorbar(true_energies, mu_values - true_energies, yerr=mu_errors, fmt="o", label="peak fits")
ax_scale.plot(E_grid, offset_line(E_grid, *offset_fit.values), "r-", label="straight-line fit")
ax_scale.errorbar([Q_BB], [offset_2039], yerr=[offset_2039_err], fmt="s", color="k", label="2039 keV")
ax_scale.axhline(0, color="gray", linewidth=0.8)
ax_scale.set_xlabel("True energy [keV]")
ax_scale.set_ylabel("fitted mu - true energy [keV]")
ax_scale.set_title("Energy scale (4.3)")
ax_scale.legend(fontsize=8)

ax_res.errorbar(true_energies, sigma_values, yerr=sigma_errors, fmt="o", label="peak fits")
ax_res.plot(E_grid, sigma_linear(E_grid, *resolution_fits["linear"].values), "r-", label="sigma = a + bE")
ax_res.plot(E_grid, sigma_sqrt(E_grid, *resolution_fits["sqrt"].values), "g--", label="sigma = sqrt(a + bE)")
ax_res.errorbar([Q_BB], [sigma_2039], yerr=[sigma_2039_err], fmt="s", color="k",
                label=f"2039 keV ({chosen_resolution})")
ax_res.set_xlabel("True energy [keV]")
ax_res.set_ylabel("fitted sigma [keV]")
ax_res.set_title("Resolution (4.4)")
ax_res.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "calibration_and_resolution.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 4.5 The signal PDF parameters, and the peak windows for steps 2-3
# ---------------------------------------------------------------------------
summary["signal_pdf"] = {
    "mu_2039_keV": round(mu_2039, 3), "mu_2039_err": round(mu_2039_err, 3),
    "sigma_2039_keV": round(sigma_2039, 3), "sigma_2039_err": round(sigma_2039_err, 3),
    "formula": "Gauss(E; mu_2039, sigma_2039); expected events in a bin = "
               "N * [CDF(right edge) - CDF(left edge)]",
}

# Peak windows mu +- 2 sigma (about 95% of a Gaussian peak, Lecture3 p. 3)
WINDOW_N_SIGMA = 2
summary["peak_windows_for_steps_2_3"] = {}
for name in ["DEP 1592", "SEP 2103"]:
    f = fits[name]
    summary["peak_windows_for_steps_2_3"][name] = {
        "mu_keV": round(f["mu"], 2), "sigma_keV": round(f["sigma"], 2),
        "low_keV": round(f["mu"] - WINDOW_N_SIGMA * f["sigma"], 2),
        "high_keV": round(f["mu"] + WINDOW_N_SIGMA * f["sigma"], 2),
    }

# ---------------------------------------------------------------------------
# 4.6 Draw the signal PDF on Target's spectrum near 2039 keV
# ---------------------------------------------------------------------------
# Only a picture of the shape: no fit to Target happens here (that is step 6).
score_target, energy_target = samples["Target"]
plot_bin_width = 2
edges = np.arange(1940, 2140 + plot_bin_width, plot_bin_width)
counts, _ = np.histogram(energy_target, bins=edges)
centers = (edges[:-1] + edges[1:]) / 2

EXAMPLE_SIGNAL_EVENTS = 20  # only to make the shape visible; not a measurement
signal_shape = EXAMPLE_SIGNAL_EVENTS * (norm.cdf(edges[1:], mu_2039, sigma_2039)
                                        - norm.cdf(edges[:-1], mu_2039, sigma_2039))

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.step(edges[:-1], counts, where="post", label="Target (all scores)")
ax.step(edges[:-1], signal_shape, where="post", color="r",
        label=f"signal shape, {EXAMPLE_SIGNAL_EVENTS} example events\n"
              f"mu = {mu_2039:.2f} keV, sigma = {sigma_2039:.2f} keV")
ax.axvspan(mu_2039 - 2 * sigma_2039, mu_2039 + 2 * sigma_2039, color="r", alpha=0.1)
ax.set_xlabel("Reconstructed energy [keV]")
ax.set_ylabel(f"counts / {plot_bin_width} keV")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "signal_pdf.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 4.7 Check: does the answer depend on the fit window?
# ---------------------------------------------------------------------------
# A systematic check (Lecture6 p. 9): refit every peak with a narrower and a
# wider window and redo 4.3-4.4. The spread of the answers is a systematic error.
summary["window_check"] = {}
for half_width in [15, 25, 40]:
    check_mu = []
    check_mu_err = []
    check_sigma = []
    check_sigma_err = []
    for name, true_energy, pool in PEAKS:
        f = fit_peak(energies_of(pool), true_energy, half_width)
        check_mu.append(f["mu"])
        check_mu_err.append(f["mu_err"])
        check_sigma.append(f["sigma"])
        check_sigma_err.append(f["sigma_err"])
    check_mu = np.array(check_mu)
    check_sigma = np.array(check_sigma)

    m_offset = least_squares_fit(offset_line, true_energies, check_mu - true_energies,
                                 np.array(check_mu_err), [0.0, 0.0])
    m_sigma = least_squares_fit(resolution_models[chosen_resolution], true_energies, check_sigma,
                                np.array(check_sigma_err), list(resolution_fits[chosen_resolution].values))
    summary["window_check"][f"plus_minus_{half_width}_keV"] = {
        "mu_2039_keV": round(Q_BB + offset_line(Q_BB, *m_offset.values), 3),
        "sigma_2039_keV": round(float(resolution_models[chosen_resolution](Q_BB, *m_sigma.values)), 3),
        "sigma_2614_keV": round(float(check_sigma[-1]), 3),
    }

# Systematic error = half the spread between the three windows (Lecture6 pp. 7-9)
check_mu_2039 = [summary["window_check"][key]["mu_2039_keV"] for key in summary["window_check"]]
check_sigma_2039 = [summary["window_check"][key]["sigma_2039_keV"] for key in summary["window_check"]]
mu_2039_syst = (max(check_mu_2039) - min(check_mu_2039)) / 2
sigma_2039_syst = (max(check_sigma_2039) - min(check_sigma_2039)) / 2
summary["signal_pdf"]["mu_2039_syst"] = round(mu_2039_syst, 3)
summary["signal_pdf"]["sigma_2039_syst"] = round(sigma_2039_syst, 3)

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
