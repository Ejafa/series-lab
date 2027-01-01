"""Offline sign-off from exported validation arrays. Never reads test data."""
from pathlib import Path
import csv,json,sys,statistics,hashlib
from .score import metrics
from .data import SETS,SEEDS
from .fetch import sha
import numpy as np

def write(path,rows):
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def report(root):
    rows,pairs,pending=[],[],[]
    summary=['# Phase 0 validation results','', 'Both masks use identical untrained initial weights within each pair. Positive percentage differences favor causal attention. No Phase 0 test scores were computed.','']
    for name in SETS:
        delta=[]
        a=np.load(root/f'{name}.npz')
        for seed in SEEDS:
            fits=[]
            for mask in 'AB':
                d=root/'runs'/name/mask/str(seed)
                if not (d/'done.json').exists():
                    pending.append(f'{name}/{mask}/{seed}')
                    continue
                cfg,res,hist,met,receipt,tracking=[json.loads((d/(k+'.json')).read_text()) for k in ('config','resources','history','metrics','done','tracking')]
                assert cfg['seed']==seed and cfg['dataset']==name and cfg['mask']==mask
                assert cfg['optimizer']=='AdamW' and cfg['protocol']=='2.1'
                assert cfg['data']==sha(root/f'{name}.npz')
                rng=np.random.default_rng(seed)
                digest=hashlib.sha256()
                for _ in range(20):
                    digest.update(rng.permutation(a['train']).tobytes())
                assert cfg['manifest']==digest.hexdigest()
                batches=(len(a['train'])+31)//32
                assert hist[-1]['examples']==20*len(a['train'])
                final=metrics(dict(np.load(d/'final_validation.npz')))
                assert abs(final['pinball']-hist[-1]['pinball'])<1e-8
                assert [r['step'] for r in hist]==[batches*i for i in range(1,21)]
                assert min(hist,key=lambda x:x['pinball'])['step']==met['best_step']==res['best_step']
                assert res['updates']==20*batches and cfg['params']==2010576
                for k in ('best','latest'): assert sha(d/(k+'.pt'))==res[k+'_sha']
                v=dict(np.load(d/'validation.npz'))
                assert np.array_equal(v['origins'],a['times'][a['val']])
                y=a['raw'][a['val'][:,None]+np.arange(1,97)]
                if name=='BTCUSDT': y=y[:,:,3:4].cumsum(1)
                np.testing.assert_allclose(v['target'],y,atol=1e-10)
                scores=metrics(v)
                for k,x in scores.items():
                    if k=='horizons':
                        for key,arr in x.items(): np.testing.assert_allclose(arr,met[k][key],atol=1e-10)
                    else: np.testing.assert_allclose(x,met[k],atol=1e-10)
                row=dict(dataset=name,mask=mask,seed=seed,gpu=cfg['gpu'],precision=cfg['precision'],
                         **res,final_pinball=final['pinball'],final_mae=final['mae'],pinball=scores['pinball'],mae=scores['mae'],mse=scores['mse'],
                         coverage=scores['coverage'],mean_width=scores['width'],
                         quantile_coverage=json.dumps(scores['quantile_coverage']),url=tracking['url'],
                         artifact=receipt['name'],initial=cfg['initial'],manifest=cfg['manifest'])
                for ref in ('last','seasonal','zero'):
                    for k in ('mae','mse'): row[ref+'_'+k]=scores.get(ref+'_'+k,'')
                    row['beats_'+ref]=(row['mae']<row[ref+'_mae']) if ref+'_mae' in scores else ''
                rows.append(row)
                fits.append((cfg,row,v['target']))
            if len(fits)==2:
                l,r=fits
                assert {k:v for k,v in l[0].items() if k!='mask'}=={k:v for k,v in r[0].items() if k!='mask'}
                assert np.array_equal(l[2],r[2])
                x,y=l[1]['pinball'],r[1]['pinball']
                delta.append(100*(x-y)/x)
                pairs.append(dict(dataset=name,seed=seed,A=x,B=y,delta_pct=delta[-1]))
        if len(delta)==3:
            avg=statistics.mean(delta)
            win='inconclusive'
            if abs(avg)>=2 and all(d*avg>0 for d in delta): win='B' if avg>0 else 'A'
            summary+=['## '+name,'',f'Paired differences (%) {delta}. Mean {avg:.4f}%, sample SD {statistics.stdev(delta):.4f} percentage points. Decision **{win}**.','']
            for mask in 'AB':
                group=[r for r in rows if r['dataset']==name and r['mask']==mask]
                for ref in (['last','seasonal'] if name=='ETTm1' else ['zero']):
                    summary.append(f"{mask} median forecast beats {ref} on MAE in {sum(r['beats_'+ref] for r in group)}/3 seeds. Mean MAE {statistics.mean(r['mae'] for r in group):.7g}, reference {group[0][ref+'_mae']:.7g}.")
            summary.append('')
    write(root/'runs.csv',rows)
    write(root/'paired.csv',pairs)
    summary+=['## Status','',f'{len(rows)}/12 verified fits, {sum(r["updates"] for r in rows)} updates. Three seeds are a screening comparison. Retain both references in the absence of agreement.','Pending: '+(', '.join(pending) or 'none'),'', 'Restart from the pinned checkout with the downloaded project folder and W&B environment using `python -m phase0.epochs --root results/phase0_adamw20`.']
    (root/'summary.md').write_text('\n'.join(summary)+'\n')
    print('\n'.join(summary))
    return pending

if __name__=='__main__': report(Path(sys.argv[1]))
