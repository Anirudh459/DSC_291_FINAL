"""Shared model for steps 6-8: template fit of the Target histogram.

Imported by step6_fit.py and step6_robustness.py, and reusable by steps 7-8 (no output of its own).

Model. After the score cut, the expected number of Target events in energy bin i is
    nu_i = theta_A * n_A,i / N_A  +  theta_B * n_B,i / N_B  +  theta_C * n_C,i / N_C
           +  theta_NLDBD * TPR * g_i
where
    theta_X   number of events of component X in Target BEFORE the cut
    n_X,i     events of sample X in bin i that pass the cut   (PDF = n_X,i / n_X,pass)
    N_X       all events of sample X (pass + fail)            (so n_X,i / N_X = pass fraction * PDF)
    g_i       fraction of a 2039 keV Gaussian signal in bin i
    TPR       fraction of signal events that pass the cut (step 2)

Fit statistic (binned Poisson likelihood), plus Gaussian constraints from the
calibration estimates theta_A = 1350 +- 100 and theta_B = 770 +- 270, and a Gaussian
constraint on the TPR from step 2:
    -ln L = sum_i [nu_i - n_i ln nu_i]  +  constraint terms
Free parameters: theta_A, theta_B, theta_C, theta_NLDBD (>= 0), TPR.

Optional extensions, all OFF by default (the nominal step 6 fit does not use them; the
robustness checks in step6_robustness.py switch them on one at a time):
  * bb=True        template statistics. The A/B/C templates are themselves Poisson counts, so each
                   bin's background prediction has a variance sum_X (theta_X / N_X)^2 n_X,i. A per-bin
                   scale factor beta_i ~ Gauss(1, that relative variance) absorbs it, solved analytically
                   (Barlow-Beeston-lite, Conway 2011).
  * use_fail=True  also fit the Target events that FAIL the cut, with the failing A/B/C templates and
                   signal fraction (1 - TPR). The failing events hold almost no signal but pin theta_B
                   and theta_C with all 3026 Target events.
  * use_priors=False  drop the Gaussian constraints on theta_A and theta_B.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

THETA_A, THETA_A_ERR = 1350.0, 100.0   # calibration estimate (before the cut), from the project description
THETA_B, THETA_B_ERR = 770.0, 270.0
SCALE = np.array([1000.0, 1000.0, 1000.0, 100.0, 1.0])  # typical size of each parameter, for the minimizer
NAMES = ["theta_A", "theta_B", "theta_C", "theta_NLDBD", "TPR"]


class Model:
    """Binned templates, Target counts and signal shape for one choice of cut / binning."""

    def __init__(self, samples, threshold, mu, sigma, tpr, tpr_err, bin_width=20, low=-40, high=3260,
                 bb=False, use_fail=False, use_priors=True):
        self.edges = np.arange(low, high + 1e-9, bin_width)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.bin_width = bin_width
        self.template = {}        # passing events per bin
        self.template_fail = {}   # failing events per bin (only used when use_fail=True)
        self.n_total = {}         # all events of the sample
        for name in ["A", "B", "C"]:
            score, energy = samples[name]
            self.template[name] = np.histogram(energy[score > threshold], bins=self.edges)[0].astype(float)
            self.template_fail[name] = np.histogram(energy[score <= threshold], bins=self.edges)[0].astype(float)
            self.n_total[name] = len(score)
        score, energy = samples["Target"]
        self.target = np.histogram(energy[score > threshold], bins=self.edges)[0].astype(float)
        self.target_fail = np.histogram(energy[score <= threshold], bins=self.edges)[0].astype(float)
        self.signal = np.diff(norm.cdf((self.edges - mu) / sigma))  # Gaussian integrated over each bin
        self.tpr, self.tpr_err = tpr, tpr_err
        self.bb, self.use_fail, self.use_priors = bb, use_fail, use_priors

    @classmethod
    def from_step5(cls, npz_file, tpr, tpr_err):
        """Build the model from the binned PDFs written by step5_apply_cut.py."""
        d = np.load(npz_file)
        model = object.__new__(cls)
        model.edges, model.centers = d["edges"], d["centers"]
        model.bin_width = float(model.edges[1] - model.edges[0])
        model.template = {name: d[name].astype(float) for name in ["A", "B", "C"]}
        model.n_total = {name: int(d["n_total_" + name]) for name in ["A", "B", "C"]}
        model.target = d["Target"].astype(float)
        model.signal = d["signal_per_bin"]
        model.tpr, model.tpr_err = tpr, tpr_err
        return model

    def with_target(self, counts):
        """Copy of the model with a different Target histogram (used for pseudo-experiments)."""
        other = object.__new__(Model)
        other.__dict__.update(self.__dict__)
        other.target = counts
        return other


def expected(model, par):
    theta_A, theta_B, theta_C, theta_N, tpr = par
    return (theta_A * model.template["A"] / model.n_total["A"]
            + theta_B * model.template["B"] / model.n_total["B"]
            + theta_C * model.template["C"] / model.n_total["C"]
            + theta_N * tpr * model.signal)


def _signal_and_background(model, par, fail=False):
    """Signal and background expectation per bin, and the template-statistics variance of the background."""
    theta_A, theta_B, theta_C, theta_N, tpr = par
    templates = model.template_fail if fail else model.template
    theta = {"A": theta_A, "B": theta_B, "C": theta_C}
    background = sum(theta[k] * templates[k] / model.n_total[k] for k in "ABC")
    variance = sum((theta[k] / model.n_total[k]) ** 2 * templates[k] for k in "ABC")
    signal = theta_N * ((1 - tpr) if fail else tpr) * model.signal
    return signal, background, variance


def _poisson_bb(counts, signal, background, variance):
    """sum_i [mu_i - n_i ln mu_i + (beta_i - 1)^2 / (2 r_i^2)] with mu_i = s_i + beta_i b_i and beta_i
    profiled analytically (it solves a quadratic): Barlow-Beeston-lite."""
    b = np.maximum(background, 1e-9)
    r2 = np.where(variance > 0, variance / b ** 2, 0.0)
    qa = b
    qb = signal - b + b ** 2 * r2
    qc = signal * b * r2 - signal - counts * b * r2
    beta = np.where(r2 > 0, (-qb + np.sqrt(np.maximum(qb ** 2 - 4 * qa * qc, 0))) / (2 * qa), 1.0)
    beta = np.maximum(beta, 1e-9)
    mu = np.maximum(signal + b * beta, 1e-9)
    penalty = np.where(r2 > 0, (beta - 1) ** 2 / (2 * np.where(r2 > 0, r2, 1.0)), 0.0)
    return np.sum(mu - counts * np.log(mu) + penalty)


def negative_log_likelihood(par, model):
    bb, use_fail = getattr(model, "bb", False), getattr(model, "use_fail", False)
    if not bb and not use_fail:
        nu = np.maximum(expected(model, par), 1e-9)   # tiny floor so ln(0) never happens
        value = np.sum(nu - model.target * np.log(nu))
    else:
        value = 0.0
        for fail, counts in [(False, model.target)] + ([(True, model.target_fail)] if use_fail else []):
            s, b, v = _signal_and_background(model, par, fail)
            if bb:
                value += _poisson_bb(counts, s, b, v)
            else:
                nu = np.maximum(s + b, 1e-9)
                value += np.sum(nu - counts * np.log(nu))
    if getattr(model, "use_priors", True):
        value += 0.5 * ((par[0] - THETA_A) / THETA_A_ERR) ** 2
        value += 0.5 * ((par[1] - THETA_B) / THETA_B_ERR) ** 2
    value += 0.5 * ((par[4] - model.tpr) / model.tpr_err) ** 2
    return value


def fit(model, fixed_theta_N=None, start=None, n_starts=3):
    """Minimize -ln L. If fixed_theta_N is given, theta_NLDBD is held at that value (profile fit).

    Returns (best parameters, minimum of -ln L).
    """
    free = [0, 1, 2, 3, 4] if fixed_theta_N is None else [0, 1, 2, 4]
    base = np.array([THETA_A, THETA_B, 900.0, 0.0 if fixed_theta_N is None else fixed_theta_N, model.tpr]) \
        if start is None else np.array(start, float)

    def objective(z):
        par = base.copy()
        par[free] = z * SCALE[free]
        if fixed_theta_N is not None:
            par[3] = fixed_theta_N
        return negative_log_likelihood(par, model)

    bounds = [(0, None)] * len(free)
    bounds[-1] = (0.3, 1.0)                       # TPR between 0.3 and 1
    best = None
    for factor in [1.0, 0.5, 1.5][:n_starts]:     # a few starts guard against a bad local minimum
        z0 = base[free] / SCALE[free]
        z0[:3] *= factor
        result = minimize(objective, z0, method="L-BFGS-B", bounds=bounds)
        if best is None or result.fun < best.fun:
            best = result
    par = base.copy()
    par[free] = best.x * SCALE[free]
    if fixed_theta_N is not None:
        par[3] = fixed_theta_N
    return par, float(best.fun)


def q_profile(model, theta_N, best_par, best_value):
    """-2 ln(L(theta_N, profiled) / L_max): how much worse theta_N is than the best fit."""
    _, value = fit(model, fixed_theta_N=theta_N, start=best_par, n_starts=1)
    return 2 * (value - best_value)


def profile_interval(model, best_par, best_value, delta=1.0):
    """68% interval (delta = 1) on theta_NLDBD from the profile likelihood."""
    hat = best_par[3]
    low, high = 0.0, hat
    if q_profile(model, 0.0, best_par, best_value) > delta:
        for _ in range(30):                       # bisection on the lower side
            mid = (low + high) / 2
            low, high = (mid, high) if q_profile(model, mid, best_par, best_value) > delta else (low, mid)
        lower = (low + high) / 2
    else:
        lower = 0.0                               # the interval runs into the theta_NLDBD >= 0 boundary
    low, high = hat, hat + 20.0
    while q_profile(model, high, best_par, best_value) < delta:
        high *= 1.6
    for _ in range(30):
        mid = (low + high) / 2
        low, high = (mid, high) if q_profile(model, mid, best_par, best_value) < delta else (low, mid)
    return lower, (low + high) / 2


def upper_limit(model, best_par, best_value, delta=1.642):
    """90% one-sided upper limit: where -2 ln(L/L_max) reaches 1.642 = (Phi^-1(0.90))^2.

    (A one-sided 90% limit uses 1.642; the value 2.706 would give a 95% one-sided limit.)
    """
    low = best_par[3]
    high = max(low, 1.0) + 20.0
    while q_profile(model, high, best_par, best_value) < delta:
        low, high = high, high * 1.6
    for _ in range(14):                           # bisection
        mid = (low + high) / 2
        low, high = (mid, high) if q_profile(model, mid, best_par, best_value) < delta else (low, mid)
    return (low + high) / 2


def metropolis(model, best_par, n_steps=250000, seed=21):
    """Bayesian posterior of all parameters: flat priors (theta >= 0, 0.3 <= TPR <= 1) times the
    likelihood above, sampled with an adaptive random-walk Metropolis chain."""
    rng = np.random.default_rng(seed)

    def log_posterior(x):
        if np.any(x[:4] < 0) or not (0.3 <= x[4] <= 1.0):
            return -np.inf
        return -negative_log_likelihood(x, model)

    def run(n, cov, x0):
        chain = np.empty((n, 5))
        x, lp, accepted = np.array(x0, float), log_posterior(x0), 0
        chol = np.linalg.cholesky(cov)
        for i in range(n):
            y = x + chol @ rng.standard_normal(5)
            lp_y = log_posterior(y)
            if np.log(rng.random()) < lp_y - lp:
                x, lp, accepted = y, lp_y, accepted + 1
            chain[i] = x
        return chain, accepted / n

    cov = np.diag(np.array([60.0, 150.0, 60.0, 3.0, 0.03]) ** 2)
    chain, _ = run(30000, cov, best_par)
    for _ in range(3):                            # adapt the proposal width to the posterior
        cov = np.cov(chain[len(chain) // 4:].T) * 2.38 ** 2 / 5
        chain, _ = run(60000, cov, chain[-1])
    cov = np.cov(chain[len(chain) // 4:].T) * 2.38 ** 2 / 5
    chain, acceptance = run(n_steps, cov, chain[-1])
    return chain[5000:], acceptance
