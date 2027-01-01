import numpy as np
import json
from pathlib import Path

def metrics(a):
    p,y,scale=a['pred'],a['target'],a['ys']
    assert np.isfinite(p).all() and np.isfinite(y).all() and (np.diff(p,axis=-1)>=0).all()
    e=(y[...,None]-p)/scale[:,None]
    q=np.arange(1,10)/10
    pin=np.maximum(q*e,(q-1)*e).mean((0,2,3))
    err=p[...,4]-y
    cov=((p[...,0]<=y)&(y<=p[...,8])).mean((0,2))
    width=(p[...,8]-p[...,0]).mean((0,2))
    h=dict(pinball=pin,mae=np.abs(err).mean((0,2)),mse=(err**2).mean((0,2)),
           coverage=cov,width=width,quantile_coverage=(y[...,None]<=p).mean((0,2)))
    for key in ('last','seasonal','zero'):
        if key in a:
            d=a[key]-y
            h[key+'_mae']=np.abs(d).mean((0,2))
            h[key+'_mse']=(d*d).mean((0,2))
    return {**{k:v.mean(0).tolist() for k,v in h.items()},'horizons':{k:v.tolist() for k,v in h.items()}}
