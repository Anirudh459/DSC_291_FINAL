import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nldbd_fit as nf
from step7_upper_limit import ROOT,DELTA,load_model
def main():
    p=argparse.ArgumentParser(); p.add_argument('--toys',type=int,default=300); p.add_argument('--seed',type=int,default=291); a=p.parse_args()
    if a.toys<1: p.error('--toys must be positive')
    m=load_model(); null,_=nf.fit(m,fixed_theta_N=0); mu=nf.expected(m,null); rng=np.random.default_rng(a.seed); limits=[]
    for _ in range(a.toys):
        toy=m.with_target(rng.poisson(mu)); par,nll=nf.fit(toy,start=null,n_starts=1); ul=nf.upper_limit(toy,par,nll,delta=DELTA)
        if not np.isfinite(ul) or abs(nf.q_profile(toy,ul,par,nll)-DELTA)>.03: raise RuntimeError('Invalid toy limit')
        limits.append(ul)
    lo,med,hi=np.quantile(limits,[.16,.5,.84]); out=ROOT/'results/step8'; out.mkdir(parents=True,exist_ok=True)
    result=dict(toys=a.toys,seed=a.seed,sensitivity_90=float(med),expected_band_68=[float(lo),float(hi)],background_only_fit=dict(zip(nf.NAMES,map(float,null))),method='Conditional plug-in Poisson pseudo-experiments; fixed auxiliary constraints and templates; same asymptotic limit as step 7')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); np.savetxt(out/'toy_limits.csv',limits,header='upper_limit_90',comments='')
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(limits,bins=30); ax.axvline(med,color='black',ls='--',label=f'Median = {med:.2f}'); ax.axvspan(lo,hi,color='gray',alpha=.18,label='Central 68%'); ax.set(xlabel='90% upper limit (pre-cut events)',ylabel='Pseudo-experiments'); ax.legend(); fig.tight_layout(); fig.savefig(out/'sensitivity.png',dpi=160); plt.close(fig); print(result)
if __name__=='__main__': main()
