import csv, io, json, zipfile, sys
from pathlib import Path
import numpy as np
from .fetch import sha, fetch

SEEDS=(42,1337,2026)
SETS=('ETTm1','BTCUSDT')
def save(root,name,x,t,cut,meta):
    btc=name=='BTCUSDT'
    valid=np.isfinite(x).all(1)
    def origins(start,end,stride):
        ids=np.arange(max(335,start-1),end-96,stride)
        bad=np.r_[0,np.cumsum(~valid)]
        return ids[bad[ids+97]==bad[ids-335]]
    train=origins(0,cut,1)
    val=origins(cut,len(x),96)
    if not btc: assert (len(train),len(val))==(34129,120)
    def y(ids):
        a=x[ids[:,None]+np.arange(1,97)]
        if not btc: return a
        target=np.cumsum(a[:,:,3:4],axis=1)
        np.testing.assert_allclose(target[:,:,0],np.log(close[ids[:,None]+np.arange(1,97)]/close[ids,None]),atol=1e-12)
        return target
    rows=x[:cut][valid[:cut]]
    xm=rows.mean(0)
    xs=rows.std(0).clip(1e-6)
    total=np.zeros(1 if btc else 7)
    square=total.copy()
    for chunk in np.array_split(train,64):
        z=y(chunk)
        total+=z.sum((0,1))
        square+=(z*z).sum((0,1))
    ym=total/(len(train)*96)
    ys=np.sqrt(np.maximum(square/(len(train)*96)-ym**2,1e-12))
    meta.update(train_end=cut,validation_end=len(x),invalid_rows=int((~valid).sum()),
                channels=['open','high','low','close','volume'] if btc else 'HUFL HULL MUFL MULL LUFL LULL OT'.split(),
                scalers={k:v.tolist() for k,v in dict(x_mean=xm,x_std=xs,y_mean=ym,y_std=ys).items()})
    arrays=dict(x=np.where(valid[:,None],(x-xm)/xs,0).astype('f'),raw=np.where(valid[:,None],x,0),
                train=train,val=val,times=t.astype('int64'),xm=xm,xs=xs,ym=ym,ys=ys)
    for k,ids in [('train',train),('validation',val)]:
        meta[k]=dict(count=len(ids),first=str(t[ids[0]]),last=str(t[ids[-1]]))
    for seed in SEEDS:
        ids=np.random.default_rng(seed).choice(train,size=(2000,32),replace=True)
        path=root/f'{name}-{seed}.npy'
        np.save(path,ids)
        meta[str(seed)]=sha(path)
    path=root/f'{name}.npz'
    np.savez_compressed(path,**arrays)
    meta['sha256']=sha(path)
    (root/f'{name}.json').write_text(json.dumps(meta,indent=2))
    print(name,meta['train'],meta['validation'],meta.get('missing_count'))
    assert np.isfinite(y(val)).all()
    return meta

def prepare(root):
    global close
    root.mkdir(parents=True,exist_ok=True)
    p=Path('benchmark/data/ETTm1.csv')
    if not p.exists():
        import urllib.request
        p.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve('https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv',p)
    assert sha(p)=='6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e'
    with p.open() as f:
        rd=csv.reader(f)
        assert next(rd)=='date HUFL HULL MUFL MULL LUFL LULL OT'.split()
        rows=[r[:8] if i<46080 else r[:1] for i,r in enumerate(rd)]
    times=np.array([r[0] for r in rows],dtype='datetime64[s]')
    assert len(rows)==69680 and (np.diff(times)==np.timedelta64(15,'m')).all()
    save(root,'ETTm1',np.array([r[1:] for r in rows[:46080]],float),times[:46080],34560,dict(source_sha256=sha(p)))
    fetch(root)
    bars={}
    malformed=[]
    for info in json.loads((root/'archives.json').read_text()):
        with zipfile.ZipFile(root/'raw'/info['name']) as z:
            with z.open(z.namelist()[0]) as stream:
                for row in csv.reader(io.TextIOWrapper(stream)):
                    unit=1000000 if info['name'][-11:-7]>='2025' else 1000
                    a=int(row[0])
                    assert a%(900*unit)==0
                    if int(row[6])!=a+900*unit-1:
                        malformed.append(str(np.datetime64(a//unit,"s")))
                        continue
                    k=a//unit
                    values=tuple(map(float,row[1:6]))
                    if k in bars: assert bars[k]==values
                    bars[k]=values
    times=np.arange(np.datetime64('2020-12-31T23:45:00'),np.datetime64('2026-01-01T00:00:00'),np.timedelta64(15,'m'))
    raw=np.array([bars.get(int(k),[np.nan]*5) for k in times.astype('int64')])
    missing=times[~np.isfinite(raw).all(1)]
    assert len(missing)<1000
    raw[(raw[:,:4]<=0).any(1)|(raw[:,4]<0)|~np.isfinite(raw).all(1)]=np.nan
    close=raw[1:,3]
    x=np.column_stack([np.log(raw[1:,:4]/raw[:-1,3,None]),np.log1p(raw[1:,4])])
    save(root,'BTCUSDT',x,times[1:],int((times[1:]<np.datetime64('2025-01-01')).sum()),
        dict(malformed_closes=malformed,missing_count=len(missing),missing_utc=missing.astype(str).tolist(),archives=sha(root/'archives.json')))
if __name__=='__main__': prepare(Path(sys.argv[1]))
