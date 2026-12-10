'''
The fit model that steps 6, 7 and 8 share: Target after the cut is fit as a
mix of A, B, C and a 2039 keV signal. This file has no output of its own;
step6_fit.py, step6_robustness.py, step7_upper_limit.py and
step8_sensitivity.py import it.

The model: after the score cut, the expected number of Target events in
energy bin i is
    nu_i = theta_A * n_A,i / N_A  +  theta_B * n_B,i / N_B  +  theta_C * n_C,i / N_C
           +  theta_NLDBD * TPR * g_i
where
    theta_X   how many events of X are in Target BEFORE the cut (what we fit)
    n_X,i     events of sample X in bin i that pass the cut
    N_X       all events of sample X, passing or not, so n_X,i / N_X = pass fraction * PDF
    g_i       fraction of the 2039 keV Gaussian signal that falls in bin i
    TPR       fraction of signal events that pass the cut (from step 2)

How well the model matches Target is measured with a binned Poisson
likelihood, plus Gaussian constraints that keep theta_A near its calibration
estimate 1350 +- 100, theta_B near 770 +- 270, and the TPR near its step 2 value:
    -ln L = sum_i [nu_i - n_i ln nu_i]  +  constraint terms
The fitted parameters are theta_A, theta_B, theta_C, theta_NLDBD (all >= 0) and the TPR.

Three optional extras are all OFF in the main step 6 fit. The robustness
checks in step6_robustness.py switch them on one at a time:
    bb=True          template statistics: the A, B and C histograms are themselves
                     Poisson counts, so each bin's background prediction has a variance
                     sum_X (theta_X / N_X)^2 n_X,i. A scale factor beta_i for each bin,
                     with a Gaussian penalty of that size, soaks it up, and is solved
                     with a formula (the "Barlow-Beeston-lite" method, Conway 2011).
    use_fail=True    also fit the Target events that FAIL the cut, using the failing
                     A, B and C histograms and a signal fraction of (1 - TPR). These events
                     hold almost no signal, but they help pin down theta_B and theta_C.
    use_priors=False drop the Gaussian constraints on theta_A and theta_B.
'''
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

# calibration estimates for A and B in Target (before the cut), from the project description
THETA_A, THETA_A_ERR = 1350.0, 100.0   # calibration estimate (before the cut), from the project description
THETA_B, THETA_B_ERR = 770.0, 270.0
SCALE = np.array([1000.0, 1000.0, 1000.0, 100.0, 1.0])  # typical size of each parameter, for the minimizer
NAMES = ["theta_A", "theta_B", "theta_C", "theta_NLDBD", "TPR"]


class Model:
    '''
    Everything the fit needs for one choice of cut and binning: the binned
    A, B and C histograms (the templates), the binned Target counts, the
    signal shape and the TPR.
    '''

    def __init__(self, samples, threshold, mu, sigma, tpr, tpr_err, bin_width=20, low=-40, high=3260,
                 bb=False, use_fail=False, use_priors=True):
        '''
        Build the model straight from the events.

        Input:
            samples: score and energy of every sample (from load_samples())
            threshold: the score cut
            mu, sigma: centre and width of the 2039 keV signal peak (from step 4)
            tpr, tpr_err: the TPR and its error (from step 2)
            bin_width, low, high: the energy bins, in keV
            bb, use_fail, use_priors: the optional extras described at the top of this file
        Output:
            none (the model's histograms are stored on it)
        '''
        # energy bins
        self.edges = np.arange(low, high + 1e-9, bin_width)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.bin_width = bin_width
        self.template = {}        # passing events per bin
        self.template_fail = {}   # failing events per bin (only used when use_fail=True)
        self.n_total = {}         # all events of the sample
        # histogram A, B and C: events that pass the cut, and events that fail it
        for name in ["A", "B", "C"]:
            score, energy = samples[name]
            self.template[name] = np.histogram(energy[score > threshold], bins=self.edges)[0].astype(float)
            self.template_fail[name] = np.histogram(energy[score <= threshold], bins=self.edges)[0].astype(float)
            self.n_total[name] = len(score)
        # histogram Target the same way
        score, energy = samples["Target"]
        self.target = np.histogram(energy[score > threshold], bins=self.edges)[0].astype(float)
        self.target_fail = np.histogram(energy[score <= threshold], bins=self.edges)[0].astype(float)
        # fraction of the signal Gaussian in each bin
        self.signal = np.diff(norm.cdf((self.edges - mu) / sigma))  # Gaussian integrated over each bin
        self.tpr, self.tpr_err = tpr, tpr_err
        self.bb, self.use_fail, self.use_priors = bb, use_fail, use_priors

    @classmethod
    def from_step5(cls, npz_file, tpr, tpr_err):
        '''
        Build the model from the histograms that step5_apply_cut.py saved,
        instead of from the events.

        Input:
            npz_file: path to results/step5/binned_pdfs.npz
            tpr, tpr_err: the TPR and its error (from step 2)
        Output:
            the model
        '''
        d = np.load(npz_file)
        # make an empty model and fill it from the saved file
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
        '''
        Make a copy of the model with a different Target histogram. Used for
        the fake (pseudo) Targets in steps 6 and 8.

        Input:
            counts: the new Target counts in each bin
        Output:
            the copied model
        '''
        other = object.__new__(Model)
        other.__dict__.update(self.__dict__)
        other.target = counts
        return other


def expected(model, par):
    '''
    The expected number of Target events in each bin after the cut:
        nu_i = theta_A * n_A,i / N_A + theta_B * n_B,i / N_B + theta_C * n_C,i / N_C
               + theta_NLDBD * TPR * g_i

    Input:
        model: the model
        par: the parameters [theta_A, theta_B, theta_C, theta_NLDBD, TPR]
    Output:
        array with the expected count in each bin
    '''
    theta_A, theta_B, theta_C, theta_N, tpr = par
    return (theta_A * model.template["A"] / model.n_total["A"]
            + theta_B * model.template["B"] / model.n_total["B"]
            + theta_C * model.template["C"] / model.n_total["C"]
            + theta_N * tpr * model.signal)


def _signal_and_background(model, par, fail=False):
    '''
    Split the expected count in each bin into its signal part and its
    background part, and also give the background's variance from the limited
    number of events in the templates (used by the bb=True option).

    Input:
        model: the model
        par: the parameters [theta_A, theta_B, theta_C, theta_NLDBD, TPR]
        fail: False for the events that pass the cut, True for those that fail it
    Output:
        signal: expected signal events in each bin
        background: expected background events in each bin
        variance: the background's variance in each bin
    '''
    theta_A, theta_B, theta_C, theta_N, tpr = par
    templates = model.template_fail if fail else model.template
    theta = {"A": theta_A, "B": theta_B, "C": theta_C}
    # background = sum over A, B, C of theta_X * n_X,i / N_X
    background = sum(theta[k] * templates[k] / model.n_total[k] for k in "ABC")
    # variance = sum over A, B, C of (theta_X / N_X)^2 * n_X,i
    variance = sum((theta[k] / model.n_total[k]) ** 2 * templates[k] for k in "ABC")
    # signal passes at the TPR, and fails at (1 - TPR)
    signal = theta_N * ((1 - tpr) if fail else tpr) * model.signal
    return signal, background, variance


def _poisson_bb(counts, signal, background, variance):
    '''
    Poisson -ln L when the background templates have their own uncertainty
    (the "Barlow-Beeston-lite" method). Each bin's background is multiplied by
    a scale factor beta_i, which pays a Gaussian penalty for moving away from 1:
        sum_i [mu_i - n_i ln mu_i + (beta_i - 1)^2 / (2 r_i^2)],  with mu_i = s_i + beta_i b_i
    The best beta_i in each bin is the solution of a quadratic equation, so we
    solve it with the quadratic formula instead of fitting it.

    Input:
        counts: observed counts in each bin
        signal, background, variance: from _signal_and_background
    Output:
        -ln L, summed over bins
    '''
    b = np.maximum(background, 1e-9)
    # r^2 = relative variance of the background in each bin
    r2 = np.where(variance > 0, variance / b ** 2, 0.0)
    # quadratic a*beta^2 + b*beta + c = 0 for the best beta in each bin
    qa = b
    qb = signal - b + b ** 2 * r2
    qc = signal * b * r2 - signal - counts * b * r2
    beta = np.where(r2 > 0, (-qb + np.sqrt(np.maximum(qb ** 2 - 4 * qa * qc, 0))) / (2 * qa), 1.0)
    beta = np.maximum(beta, 1e-9)
    mu = np.maximum(signal + b * beta, 1e-9)
    penalty = np.where(r2 > 0, (beta - 1) ** 2 / (2 * np.where(r2 > 0, r2, 1.0)), 0.0)
    return np.sum(mu - counts * np.log(mu) + penalty)


def negative_log_likelihood(par, model):
    '''
    How badly a set of parameters matches Target: the binned Poisson -ln L,
    plus the Gaussian constraint terms. Smaller is better.

    Input:
        par: the parameters [theta_A, theta_B, theta_C, theta_NLDBD, TPR]
        model: the model
    Output:
        -ln L
    '''
    bb, use_fail = getattr(model, "bb", False), getattr(model, "use_fail", False)
    if not bb and not use_fail:
        # the main fit: Poisson -ln L = sum_i [nu_i - n_i ln nu_i]
        nu = np.maximum(expected(model, par), 1e-9)   # tiny floor so ln(0) never happens
        value = np.sum(nu - model.target * np.log(nu))
    else:
        # the optional extras: passing events, plus failing events if use_fail is on
        value = 0.0
        for fail, counts in [(False, model.target)] + ([(True, model.target_fail)] if use_fail else []):
            s, b, v = _signal_and_background(model, par, fail)
            if bb:
                value += _poisson_bb(counts, s, b, v)
            else:
                nu = np.maximum(s + b, 1e-9)
                value += np.sum(nu - counts * np.log(nu))
    # Gaussian constraints: 0.5 * ((value - estimate) / error)^2 for theta_A and theta_B
    if getattr(model, "use_priors", True):
        value += 0.5 * ((par[0] - THETA_A) / THETA_A_ERR) ** 2
        value += 0.5 * ((par[1] - THETA_B) / THETA_B_ERR) ** 2
    # and the same for the TPR
    value += 0.5 * ((par[4] - model.tpr) / model.tpr_err) ** 2
    return value


def fit(model, fixed_theta_N=None, start=None, n_starts=3):
    '''
    Find the parameters that make -ln L as small as possible. If fixed_theta_N
    is given, the signal theta_NLDBD is held at that value and only the other
    parameters move (this is what the profile likelihood needs).

    Input:
        model: the model
        fixed_theta_N: hold theta_NLDBD at this value, or None to fit it too
        start: starting parameters, or None to start from the calibration estimates
        n_starts: how many different starting points to try (1 to 3)
    Output:
        the best parameters [theta_A, theta_B, theta_C, theta_NLDBD, TPR],
        and the smallest -ln L
    '''
    # which parameters move: all five, or all but theta_NLDBD
    free = [0, 1, 2, 3, 4] if fixed_theta_N is None else [0, 1, 2, 4]
    base = np.array([THETA_A, THETA_B, 900.0, 0.0 if fixed_theta_N is None else fixed_theta_N, model.tpr]) \
        if start is None else np.array(start, float)

    # the minimiser works on the parameters divided by their typical size (SCALE)
    def objective(z):
        par = base.copy()
        par[free] = z * SCALE[free]
        if fixed_theta_N is not None:
            par[3] = fixed_theta_N
        return negative_log_likelihood(par, model)

    # the thetas can't go below 0
    bounds = [(0, None)] * len(free)
    bounds[-1] = (0.3, 1.0)                       # TPR between 0.3 and 1
    # minimise with SciPy's L-BFGS-B from each starting point, and keep the best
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
    '''
    How much worse the fit gets when the signal is held at theta_N and
    everything else is refit:
        q = -2 ln(L(theta_N, everything else refit) / L_max) = 2 * (-ln L at theta_N - smallest -ln L)

    Input:
        model: the model
        theta_N: the signal value to test
        best_par, best_value: the best-fit parameters and smallest -ln L
    Output:
        q (0 at the best fit, bigger the worse theta_N fits)
    '''
    _, value = fit(model, fixed_theta_N=theta_N, start=best_par, n_starts=1)
    return 2 * (value - best_value)


def profile_interval(model, best_par, best_value, delta=1.0):
    '''
    The 68% interval on theta_NLDBD: the range where q stays below 1. Each
    edge is found by bisection (halving the search range again and again).

    Input:
        model: the model
        best_par, best_value: the best-fit parameters and smallest -ln L
        delta: how far q rises at the edges (1 for a 68% interval)
    Output:
        the lower and upper edges of the interval
    '''
    hat = best_par[3]
    # lower edge, between 0 and the best fit
    low, high = 0.0, hat
    if q_profile(model, 0.0, best_par, best_value) > delta:
        for _ in range(30):                       # bisection on the lower side
            mid = (low + high) / 2
            low, high = (mid, high) if q_profile(model, mid, best_par, best_value) > delta else (low, mid)
        lower = (low + high) / 2
    else:
        lower = 0.0                               # the interval runs into the theta_NLDBD >= 0 boundary
    # upper edge: first step out until q passes delta, then bisect
    low, high = hat, hat + 20.0
    while q_profile(model, high, best_par, best_value) < delta:
        high *= 1.6
    for _ in range(30):
        mid = (low + high) / 2
        low, high = (mid, high) if q_profile(model, mid, best_par, best_value) < delta else (low, mid)
    return lower, (low + high) / 2


def upper_limit(model, best_par, best_value, delta=1.642):
    '''
    The 90% upper limit on theta_NLDBD: the signal value above the best fit
    where q reaches 1.642 = (Phi^-1(0.90))^2, the one-sided 90% value.
    (2.706 would give a 95% one-sided limit.)

    Input:
        model: the model
        best_par, best_value: the best-fit parameters and smallest -ln L
        delta: the q value that defines the limit
    Output:
        the upper limit on theta_NLDBD (events before the cut)
    '''
    # step out from the best fit until q passes delta
    low = best_par[3]
    high = max(low, 1.0) + 20.0
    while q_profile(model, high, best_par, best_value) < delta:
        low, high = high, high * 1.6
    # then bisect to find where q = delta
    for _ in range(14):                           # bisection
        mid = (low + high) / 2
        low, high = (mid, high) if q_profile(model, mid, best_par, best_value) < delta else (low, mid)
    return (low + high) / 2


def metropolis(model, best_par, n_steps=250000, seed=21):
    '''
    Sample the Bayesian posterior of all five parameters with a Markov Chain
    Monte Carlo (MCMC): a random-walk Metropolis chain. The posterior is the
    likelihood (with its constraint terms) times flat priors that only require
    theta >= 0 and 0.3 <= TPR <= 1. The step size is tuned to the posterior
    in a few warm-up runs first.

    Input:
        model: the model
        best_par: where the chain starts (the best fit)
        n_steps: length of the final chain
        seed: random seed, so the result is reproducible
    Output:
        the chain (one row per step, after dropping the first 5,000 as burn-in),
        and the fraction of proposed steps that were accepted
    '''
    rng = np.random.default_rng(seed)

    # log posterior = -(-ln L), or minus infinity outside the allowed region
    def log_posterior(x):
        if np.any(x[:4] < 0) or not (0.3 <= x[4] <= 1.0):
            return -np.inf
        return -negative_log_likelihood(x, model)

    # one chain of n steps: propose a random step, accept it with probability L(new) / L(old)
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

    # warm-up: start with a rough step size, then resize it from the chain's spread 3 times
    cov = np.diag(np.array([60.0, 150.0, 60.0, 3.0, 0.03]) ** 2)
    chain, _ = run(30000, cov, best_par)
    for _ in range(3):                            # adapt the proposal width to the posterior
        cov = np.cov(chain[len(chain) // 4:].T) * 2.38 ** 2 / 5
        chain, _ = run(60000, cov, chain[-1])
    # final chain, continuing from where the warm-up ended
    cov = np.cov(chain[len(chain) // 4:].T) * 2.38 ** 2 / 5
    chain, acceptance = run(n_steps, cov, chain[-1])
    return chain[5000:], acceptance
