'''
Step 7: the 90% upper limit on the number of signal events (theta_NLDBD).

We use the same fit as step 6. Starting from the best fit, we raise the signal
until the fit gets worse by a set amount, refitting everything else at each
value (the profile likelihood):
    q(theta) = -2 ln(L(theta, everything else refit) / L_max)
The upper limit is where q reaches
    (Phi^-1(0.90))^2 = 1.642
which is the one-sided 90% value. theta_NLDBD counts signal events in Target
before the cut.

How to run it (from the repo root, after steps 2, 5 and 6):
    python3 src/step7_upper_limit.py

Input files:
    results/step2/summary.json        the TPR and its error
    results/step5/binned_pdfs.npz     the binned A, B, C histograms, Target histogram and signal shape

Output files (in results/step7/):
    summary.json              the best fit, the 90% upper limit, and q at the limit
    profile_likelihood.png    q against theta_NLDBD, with the limit marked
'''
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # save figures to files, no window
import matplotlib.pyplot as plt
from scipy.stats import norm
import nldbd_fit as nf

# the repo folder (one level above src/)
ROOT = Path(__file__).resolve().parents[1]
# q value for a one-sided 90% limit: (Phi^-1(0.90))^2 = 1.642
DELTA = float(norm.ppf(.90)**2)


def load_model():
    '''
    Build the fit model from the step 5 histograms, using the TPR from step 2.

    Input:
        none (reads results/step2/summary.json and results/step5/binned_pdfs.npz)
    Output:
        the fit model (see nldbd_fit.py)
    '''
    # TPR and its Monte Carlo error from step 2
    t = json.loads((ROOT/'results/step2/summary.json').read_text())['tpr']
    return nf.Model.from_step5(ROOT/'results/step5/binned_pdfs.npz', t['value'], t['mc_std'])


def main():
    '''
    Fit Target, find the 90% upper limit, check it, and save the numbers and the plot.

    Input:
        none
    Output:
        none (writes results/step7/summary.json and profile_likelihood.png)
    '''
    # best fit, then the upper limit
    m = load_model()
    par, nll = nf.fit(m)
    ul = nf.upper_limit(m, par, nll, delta=DELTA)

    # check: q at the limit should be 1.642
    q = nf.q_profile(m, ul, par, nll)
    assert abs(q-DELTA) < .02

    # save the numbers
    out = ROOT/'results/step7'
    out.mkdir(parents=True, exist_ok=True)
    result = dict(best_fit_before_cut=dict(zip(nf.NAMES, map(float, par))), upper_limit_90=float(ul), critical_q=DELTA, q_at_limit=float(q), method='One-sided asymptotic profile likelihood; fixed templates')
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')

    # q at 90 signal values from 0 to 1.6 times the limit
    x = np.linspace(0, ul*1.6, 90)
    y = [nf.q_profile(m, s, par, nll) for s in x]

    # plot q, the 1.642 line, and the limit
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, y, label='Profile likelihood')
    ax.axhline(DELTA, ls='--', color='gray', label='90% one-sided threshold')
    ax.axvline(ul, ls='--', color='tab:red', label=f'Upper limit = {ul:.2f}')
    ax.set(xlabel='Pre-cut NLDBD yield (events)', ylabel=r'$-2\log(L/L_{max})$')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'profile_likelihood.png', dpi=160)
    plt.close(fig)
    print(result)


if __name__ == '__main__':
    main()
