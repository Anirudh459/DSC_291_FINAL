import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
import nldbd_fit as nf
ROOT=Path(__file__).resolve().parents[1]
DELTA=float(norm.ppf(.90)**2)
def load_model():
    t=json.loads((ROOT/'results/step2/summary.json').read_text())['tpr']
    return nf.Model.from_step5(ROOT/'results/step5/binned_pdfs.npz',t['value'],t['mc_std'])
def main():
    m=load_model(); par,nll=nf.fit(m); ul=nf.upper_limit(m,par,nll,delta=DELTA)
    q=nf.q_profile(m,ul,par,nll); assert abs(q-DELTA)<.02
    out=ROOT/'results/step7'; out.mkdir(parents=True,exist_ok=True)
    result=dict(best_fit_before_cut=dict(zip(nf.NAMES,map(float,par))),upper_limit_90=float(ul),critical_q=DELTA,q_at_limit=float(q),method='One-sided asymptotic profile likelihood; fixed templates')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    x=np.linspace(0,ul*1.6,90); y=[nf.q_profile(m,s,par,nll) for s in x]
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(x,y,label='Profile likelihood'); ax.axhline(DELTA,ls='--',color='gray',label='90% one-sided threshold'); ax.axvline(ul,ls='--',color='tab:red',label=f'Upper limit = {ul:.2f}'); ax.set(xlabel='Pre-cut NLDBD yield (events)',ylabel=r'$-2\log(L/L_{max})$'); ax.legend(); fig.tight_layout(); fig.savefig(out/'profile_likelihood.png',dpi=160); plt.close(fig)
    print(result)
if __name__=='__main__': main()
