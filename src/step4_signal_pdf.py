'''
Step 4: work out the shape of the signal peak at 2039 keV (the signal PDF).

There is no known line at 2039 keV, so we fit the calibration peaks we do
know, learn how far off and how wide our predicted energies are at each one,
and read both off at 2039 keV. The signal PDF is a Gaussian with that centre
(mu_2039) and width (sigma_2039). Target is never used to fit anything here,
so the analysis stays blind.

How to run it (from the repo root, after step 1):
    python3 src/step4_signal_pdf.py

Input files:
    results/combined_predictions.npy     our classifier score and predicted energy for every event
    final_data/final_cohort_indices.npz  which events belong to samples A, B, C and Target

Output files:
    results/step4/peak_fits.png                   the fit of every calibration peak
    results/step4/calibration_and_resolution.png  how far off (left) and how wide (right) each peak is, against energy
    results/step4/signal_pdf.png                  the signal shape drawn on Target near 2039 keV
    results/step4/summary.json                    every number the later steps need: mu_2039 and sigma_2039
                                                  (steps 5-8) and the 1592 / 2103 keV peak windows (steps 2-3)
'''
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

# true energies (keV) of the thorium-chain lines we can see in A, B and C
# 1592 and 2103 keV are the double- and single-escape peaks of the 2614 keV line:
#   2614.511 - 2 * 510.999 = 1592.513,   2614.511 - 510.999 = 2103.512
# the energies of the other lines come from thorium-chain decay tables
# the 511 keV line is left out: it is wider than the others for a physics reason
# (Doppler broadening), so its width doesn't tell us about our energy model
PEAKS = [
    # (name,      true energy, samples to pool)
    ("Pb212 239",  238.632, ["A", "B", "C"]),
    ("Tl208 583",  583.187, ["A", "B", "C"]),
    ("Bi212 727",  727.330, ["A", "B", "C"]),
    ("Tl208 861",  860.557, ["A", "B", "C"]),
    ("DEP 1592",  1592.513, ["A"]),   # only in A, the same sample step 2 uses
    ("SEP 2103",  2103.512, ["B"]),   # only in B, the same sample step 3 uses
    ("Tl208 2614", 2614.511, ["A", "B", "C"]),
]

FIT_HALF_WIDTH = 25   # keV on each side of the true energy
FIT_BIN_WIDTH = 1     # keV, narrower than every peak's sigma except the 239 keV line


def energies_of(sample_names):
    '''
    Put the energies of several samples together into one array, so a peak
    can be fit with more events.

    Input:
        sample_names: list of sample names, for example ["A", "B", "C"]
    Output:
        one array with the predicted energies of all events in those samples
    '''
    pieces = []
    for name in sample_names:
        score, energy = samples[name]
        pieces.append(energy)
    return np.concatenate(pieces)


def fit_peak(energy, true_energy, half_width):
    '''
    Fit one calibration peak with a Gaussian (the peak) sitting on a sloped
    straight line (the background under it).

    We histogram the energies near the peak in 1 keV bins. In each bin the
    expected count is:
        signal events in the bin = S * [Gaussian CDF(right edge) - Gaussian CDF(left edge)]
        background in the bin    = (b0 + b1 * (bin centre - true energy)) * bin width
    We compare expected and observed counts with a binned Poisson likelihood:
        -2 ln L = 2 * sum_i [ mu_i - n_i + n_i * ln(n_i / mu_i) ]   (the n_i ln term is 0 when n_i = 0)
    We use this instead of a least-squares chi2 because many bins have 0-5 counts,
    where sqrt(n) errors are wrong (and undefined for n = 0).

    Input:
        energy: predicted energies of the events to fit
        true_energy: the known energy of the line, in keV
        half_width: how far on each side of the line to fit, in keV
    Output:
        a dictionary with the fitted peak size (S), centre (mu) and width (sigma)
        and their errors, the background line (b0, b1), the fit quality
        (fit statistic, degrees of freedom, p-value), and the binned data and
        fitted curve for plotting
    '''
    # histogram the energies in the fit window
    edges = np.arange(true_energy - half_width, true_energy + half_width + FIT_BIN_WIDTH, FIT_BIN_WIDTH)
    counts, _ = np.histogram(energy, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2

    def expected_counts(S, mu, sigma, b0, b1):
        # Gaussian peak: S times the fraction of the Gaussian that falls in each bin
        signal = S * (norm.cdf(edges[1:], mu, sigma) - norm.cdf(edges[:-1], mu, sigma))
        # sloped straight-line background
        background = (b0 + b1 * (centers - true_energy)) * FIT_BIN_WIDTH
        return signal + background

    def minus_two_log_likelihood(S, mu, sigma, b0, b1):
        expected = expected_counts(S, mu, sigma, b0, b1)
        if np.any(expected <= 0):
            return 1e12  # a negative expected count is impossible; push the fit away
        # -2 ln L = 2 * sum_i [ mu_i - n_i + n_i * ln(n_i / mu_i) ]
        terms = expected - counts
        nonzero = counts > 0
        terms[nonzero] = terms[nonzero] + counts[nonzero] * np.log(counts[nonzero] / expected[nonzero])
        return 2 * np.sum(terms)

    # starting values: background from the median bin, signal = what is left over
    b0_start = np.median(counts) / FIT_BIN_WIDTH
    S_start = max(np.sum(counts) - b0_start * len(counts) * FIT_BIN_WIDTH, 10)

    # minimise -2 ln L with Minuit, starting from the guesses above
    m = Minuit(minus_two_log_likelihood, S=S_start, mu=true_energy, sigma=3.0, b0=b0_start, b1=0.0)
    m.errordef = Minuit.LEAST_SQUARES  # -2 ln L changes by 1 at one standard deviation
    m.limits["S"] = (0, None)
    m.limits["sigma"] = (0.3, 15)
    m.migrad()   # gradient-based minimization
    m.hesse()    # errors from the inverse Hessian

    # goodness of fit: p-value of the fit statistic for (bins - 5 fitted parameters) degrees of freedom
    n_dof = len(counts) - 5  # bins minus fitted parameters
    return {
        "S": m.values["S"], "S_err": m.errors["S"],
        "mu": m.values["mu"], "mu_err": m.errors["mu"],
        "sigma": m.values["sigma"], "sigma_err": m.errors["sigma"],
        "b0": m.values["b0"], "b1": m.values["b1"],
        "fit_statistic": m.fval, "n_dof": n_dof,
        "p_value": chi2.sf(m.fval, n_dof),  # goodness of fit
        "valid": m.valid,
        "edges": edges, "counts": counts, "expected": expected_counts(*m.values),
    }


# fit every calibration peak, using the samples listed for it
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

# plot every peak with its fit, one panel per peak
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (name, true_energy, pool) in zip(axes.flat, PEAKS):
    f = fits[name]
    centers = (f["edges"][:-1] + f["edges"][1:]) / 2
    # data with sqrt(N) error bars, and the fitted curve in red
    ax.errorbar(centers, f["counts"], yerr=np.sqrt(f["counts"]), fmt=".", markersize=3, label="data")
    ax.plot(centers, f["expected"], "r-", label="fit")
    ax.axvline(true_energy, linestyle=":", color="gray")
    ax.set_title(f"{name} keV ({'+'.join(pool)})\n"
                 f"mu = {f['mu']:.2f} ± {f['mu_err']:.2f}, sigma = {f['sigma']:.2f} ± {f['sigma_err']:.2f}",
                 fontsize=9)
    ax.set_xlabel("Reconstructed energy [keV]")
    ax.set_ylabel(f"counts / {FIT_BIN_WIDTH} keV")
axes.flat[0].legend(fontsize=8)
# 7 peaks in 8 panels: hide the empty one
axes.flat[-1].axis("off")
fig.tight_layout()
fig.savefig(OUT / "peak_fits.png", dpi=150)
plt.close(fig)

# arrays of the fitted centres and widths, for the straight-line fits below
true_energies = np.array([true_energy for name, true_energy, pool in PEAKS])
mu_values = np.array([fits[name]["mu"] for name, true_energy, pool in PEAKS])
mu_errors = np.array([fits[name]["mu_err"] for name, true_energy, pool in PEAKS])
sigma_values = np.array([fits[name]["sigma"] for name, true_energy, pool in PEAKS])
sigma_errors = np.array([fits[name]["sigma_err"] for name, true_energy, pool in PEAKS])


def least_squares_fit(model, x, y, y_err, start):
    '''
    Fit a curve through points that have error bars, by making the chi-square
    as small as possible:
        chi2 = sum_i (y_i - model(x_i))^2 / y_err_i^2

    Input:
        model: the curve, a function model(x, p0, p1, ...)
        x, y, y_err: the points and their error bars
        start: starting guesses for the parameters p0, p1, ...
    Output:
        the Minuit object after the fit. Its .values are the best parameters,
        and its .covariance tells us their errors.
    '''
    # chi2 = sum of (data - model)^2 / error^2 over the points
    def chi_square(*params):
        return np.sum((y - model(x, *params)) ** 2 / y_err ** 2)

    m = Minuit(chi_square, *start, name=[f"p{i}" for i in range(len(start))])
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad()
    m.hesse()
    return m


def value_and_error_at(model, m, x0):
    '''
    Read a fitted curve off at one point, with an error bar. The error comes
    from the uncertainty on the fitted parameters:
        sigma_y^2 = sum_ij (dy/dp_i) (dy/dp_j) V_ij
    where V is the parameters' covariance and the derivatives are taken numerically.

    Input:
        model: the curve, a function model(x, p0, p1, ...)
        m: the Minuit object from least_squares_fit
        x0: where to read the curve off (here, 2039 keV)
    Output:
        the curve's value at x0, and its error
    '''
    params = np.array(m.values)
    covariance = np.array(m.covariance)
    y0 = model(x0, *params)
    # derivative of the curve with respect to each parameter: nudge it a tiny step
    gradient = np.zeros(len(params))
    for i in range(len(params)):
        step = 1e-6 * max(abs(params[i]), 1.0)
        shifted = params.copy()
        shifted[i] = shifted[i] + step
        gradient[i] = (model(x0, *shifted) - y0) / step
    variance = gradient @ covariance @ gradient
    return float(y0), float(np.sqrt(variance))


def offset_line(E, p0, p1):
    '''
    Straight line for how far off our energies read: (fitted mu - true energy)
    against true energy. It is written around 2039 keV, so p0 is directly the
    offset at 2039 keV.

    Input:
        E: true energy in keV
        p0, p1: the line's offset at 2039 keV and its slope
    Output:
        the expected offset (fitted mu - true energy) at E
    '''
    return p0 + p1 * (E - Q_BB)  # centered at 2039 so p0 is the offset at 2039 directly


# energy scale: fit the offsets with a straight line and read it at 2039 keV,
# which tells us where a true 2039 keV event lands in our predicted energy
offset_fit = least_squares_fit(offset_line, true_energies, mu_values - true_energies, mu_errors, [0.0, 0.0])
offset_2039, offset_2039_err = value_and_error_at(offset_line, offset_fit, Q_BB)
mu_2039 = Q_BB + offset_2039
mu_2039_err = offset_2039_err

# 7 points, 2 parameters, so 5 degrees of freedom
n_dof_offset = len(PEAKS) - 2
summary["energy_scale"] = {
    "model": "mu_fit - E_true = p0 + p1 * (E_true - 2039)",
    "p0_keV": round(offset_fit.values["p0"], 3), "p0_err": round(offset_fit.errors["p0"], 3),
    "p1": round(offset_fit.values["p1"], 6), "p1_err": round(offset_fit.errors["p1"], 6),
    "chi2": round(offset_fit.fval, 2), "n_dof": n_dof_offset,
    "p_value": round(chi2.sf(offset_fit.fval, n_dof_offset), 4),
}


def sigma_linear(E, a, b):
    '''
    Peak width growing in a straight line with energy: sigma = a + b * E

    Input:
        E: true energy in keV
        a, b: the line's parameters
    Output:
        the peak width sigma at E, in keV
    '''
    return a + b * E


def sigma_sqrt(E, a, b):
    '''
    The usual peak width for germanium detectors: sigma = sqrt(a + b * E).
    a comes from electronic noise, and b * E from how many charges an event makes.

    Input:
        E: true energy in keV
        a, b: the curve's parameters
    Output:
        the peak width sigma at E, in keV
    '''
    return np.sqrt(np.abs(a + b * E))


# resolution: fit the peak widths with both shapes and compare them by chi2
resolution_fits = {
    "linear": least_squares_fit(sigma_linear, true_energies, sigma_values, sigma_errors, [0.5, 0.002]),
    "sqrt": least_squares_fit(sigma_sqrt, true_energies, sigma_values, sigma_errors, [1.0, 0.01]),
}
resolution_models = {"linear": sigma_linear, "sqrt": sigma_sqrt}

# read each shape off at 2039 keV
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

# use the shape with the smaller chi2 (both have 2 parameters, so chi2 compares them directly)
if resolution_fits["linear"].fval <= resolution_fits["sqrt"].fval:
    chosen_resolution = "linear"
else:
    chosen_resolution = "sqrt"
sigma_2039, sigma_2039_err = value_and_error_at(resolution_models[chosen_resolution],
                                                resolution_fits[chosen_resolution], Q_BB)
summary["resolution"]["chosen"] = chosen_resolution

# plot: offsets (left) and widths (right) against true energy, with 2039 keV marked in black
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

# the signal PDF: a Gaussian with centre mu_2039 and width sigma_2039
summary["signal_pdf"] = {
    "mu_2039_keV": round(mu_2039, 3), "mu_2039_err": round(mu_2039_err, 3),
    "sigma_2039_keV": round(sigma_2039, 3), "sigma_2039_err": round(sigma_2039_err, 3),
    "formula": "Gauss(E; mu_2039, sigma_2039); expected events in a bin = "
               "N * [CDF(right edge) - CDF(left edge)]",
}

# peak windows mu +- 2 sigma (about 95% of a Gaussian peak) for steps 2 and 3
WINDOW_N_SIGMA = 2
summary["peak_windows_for_steps_2_3"] = {}
for name in ["DEP 1592", "SEP 2103"]:
    f = fits[name]
    summary["peak_windows_for_steps_2_3"][name] = {
        "mu_keV": round(f["mu"], 2), "sigma_keV": round(f["sigma"], 2),
        "low_keV": round(f["mu"] - WINDOW_N_SIGMA * f["sigma"], 2),
        "high_keV": round(f["mu"] + WINDOW_N_SIGMA * f["sigma"], 2),
    }

# draw the signal shape on Target's spectrum near 2039 keV, in 2 keV bins
# this is only a picture of the shape: nothing is fitted to Target here (that is step 6)
score_target, energy_target = samples["Target"]
plot_bin_width = 2
edges = np.arange(1940, 2140 + plot_bin_width, plot_bin_width)
counts, _ = np.histogram(energy_target, bins=edges)
centers = (edges[:-1] + edges[1:]) / 2

# expected signal events per bin = N * [CDF(right edge) - CDF(left edge)], for N example events
EXAMPLE_SIGNAL_EVENTS = 20  # only to make the shape visible; not a measurement
signal_shape = EXAMPLE_SIGNAL_EVENTS * (norm.cdf(edges[1:], mu_2039, sigma_2039)
                                        - norm.cdf(edges[:-1], mu_2039, sigma_2039))

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.step(edges[:-1], counts, where="post", label="Target (all scores)")
ax.step(edges[:-1], signal_shape, where="post", color="r",
        label=f"signal shape, {EXAMPLE_SIGNAL_EVENTS} example events\n"
              f"mu = {mu_2039:.2f} keV, sigma = {sigma_2039:.2f} keV")
# shade mu_2039 +- 2 sigma_2039
ax.axvspan(mu_2039 - 2 * sigma_2039, mu_2039 + 2 * sigma_2039, color="r", alpha=0.1)
ax.set_xlabel("Reconstructed energy [keV]")
ax.set_ylabel(f"counts / {plot_bin_width} keV")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "signal_pdf.png", dpi=150)
plt.close(fig)

# check: does the answer depend on the fit window?
# refit every peak with windows of +-15, 25 and 40 keV, and redo the two
# straight-line fits each time. The spread of the answers is a systematic error.
summary["window_check"] = {}
for half_width in [15, 25, 40]:
    # refit every peak with this window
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

    # redo the energy-scale and resolution fits, and read them at 2039 keV
    m_offset = least_squares_fit(offset_line, true_energies, check_mu - true_energies,
                                 np.array(check_mu_err), [0.0, 0.0])
    m_sigma = least_squares_fit(resolution_models[chosen_resolution], true_energies, check_sigma,
                                np.array(check_sigma_err), list(resolution_fits[chosen_resolution].values))
    summary["window_check"][f"plus_minus_{half_width}_keV"] = {
        "mu_2039_keV": round(Q_BB + offset_line(Q_BB, *m_offset.values), 3),
        "sigma_2039_keV": round(float(resolution_models[chosen_resolution](Q_BB, *m_sigma.values)), 3),
        "sigma_2614_keV": round(float(check_sigma[-1]), 3),
    }

# systematic error = half the spread between the three windows
check_mu_2039 = [summary["window_check"][key]["mu_2039_keV"] for key in summary["window_check"]]
check_sigma_2039 = [summary["window_check"][key]["sigma_2039_keV"] for key in summary["window_check"]]
mu_2039_syst = (max(check_mu_2039) - min(check_mu_2039)) / 2
sigma_2039_syst = (max(check_sigma_2039) - min(check_sigma_2039)) / 2
summary["signal_pdf"]["mu_2039_syst"] = round(mu_2039_syst, 3)
summary["signal_pdf"]["sigma_2039_syst"] = round(sigma_2039_syst, 3)

# save the numbers
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print(f"\nFigures and summary written to {OUT}")
