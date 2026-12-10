'''
Step 8: the sensitivity, i.e. the upper limit we would expect to get if
Target had no signal at all.

We fit Target with the signal held at 0, and use that fit as the "no signal"
expectation. Then we make many fake (pseudo) Targets: in each bin we draw a
Poisson number around that expectation. Each fake Target gets the same fit and
90% upper limit as step 7.
    sensitivity  = the median of the fake limits
    68% band     = the 16th to 84th percentile of the fake limits
If the real limit from step 7 is inside the band, it is what we expect from
background alone.

How to run it (from the repo root, after step 7; 300 fake Targets by default):
    python3 src/step8_sensitivity.py
or, to choose the number of fake Targets and the random seed:
    python3 src/step8_sensitivity.py --toys 300 --seed 291

Input files:
    results/step2/summary.json        the TPR and its error
    results/step5/binned_pdfs.npz     the binned A, B, C histograms, Target histogram and signal shape

Output files (in results/step8/):
    summary.json      the sensitivity, the 68% band and the no-signal fit
    toy_limits.csv    the upper limit of every fake Target
    sensitivity.png   histogram of the fake limits, with the median and 68% band
'''
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # save figures to files, no window
import matplotlib.pyplot as plt
import nldbd_fit as nf
# reuse the repo folder, the 1.642 limit value and the model from step 7
from step7_upper_limit import ROOT, DELTA, load_model


def main():
    '''
    Make the fake Targets, find each one's upper limit, and save the numbers and the plot.

    Input:
        none (reads --toys and --seed from the command line)
    Output:
        none (writes results/step8/summary.json, toy_limits.csv and sensitivity.png)
    '''
    # optional --toys and --seed on the command line
    p = argparse.ArgumentParser()
    p.add_argument('--toys', type=int, default=300)
    p.add_argument('--seed', type=int, default=291)
    a = p.parse_args()
    if a.toys < 1:
        p.error('--toys must be positive')

    # fit with the signal held at 0: its expected counts are the "no signal" expectation
    m = load_model()
    null, _ = nf.fit(m, fixed_theta_N=0)
    mu = nf.expected(m, null)
    rng = np.random.default_rng(a.seed)
    limits = []

    for _ in range(a.toys):
        # fake Target: a Poisson draw in each bin, then the same fit and limit as step 7
        toy = m.with_target(rng.poisson(mu))
        par, nll = nf.fit(toy, start=null, n_starts=1)
        ul = nf.upper_limit(toy, par, nll, delta=DELTA)
        # check: the limit is a real number and q there is 1.642
        if not np.isfinite(ul) or abs(nf.q_profile(toy, ul, par, nll)-DELTA) > .03:
            raise RuntimeError('Invalid toy limit')
        limits.append(ul)

    # sensitivity = median of the fake limits; 68% band = 16th to 84th percentile
    lo, med, hi = np.quantile(limits, [.16, .5, .84])

    # save the numbers and every fake limit
    out = ROOT/'results/step8'
    out.mkdir(parents=True, exist_ok=True)
    result = dict(toys=a.toys, seed=a.seed, sensitivity_90=float(med), expected_band_68=[float(lo), float(hi)], background_only_fit=dict(zip(nf.NAMES, map(float, null))), method='Conditional plug-in Poisson pseudo-experiments; fixed auxiliary constraints and templates; same asymptotic limit as step 7')
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savetxt(out/'toy_limits.csv', limits, header='upper_limit_90', comments='')

    # histogram of the fake limits, with the median and the 68% band
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(limits, bins=30)
    ax.axvline(med, color='black', ls='--', label=f'Median = {med:.2f}')
    ax.axvspan(lo, hi, color='gray', alpha=.18, label='Central 68%')
    ax.set(xlabel='90% upper limit (pre-cut events)', ylabel='Pseudo-experiments')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'sensitivity.png', dpi=160)
    plt.close(fig)
    print(result)


if __name__ == '__main__':
    main()
