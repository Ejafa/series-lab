import sys, time, json, hashlib, random, platform, subprocess, os, argparse
from pathlib import Path
import numpy as np
import torch
from .data import SETS,SEEDS
from .fetch import sha
from .model import Model,optimizers,loss,rates
from .score import metrics

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def fingerprint(model):
    h=hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def atom(path,writer):
    temp=path.with_suffix(path.suffix+'.part')
    writer(temp)
    temp.replace(path)

def dump(path,obj):
    atom(path,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False)))

class Data:
    def __init__(self,root,name,seed):
        meta=json.loads((root/f'{name}.json').read_text())
        npz=root/f'{name}.npz'
        ids=root/f'{name}-{seed}.npy'
        self.manifest=sha(ids)
        self.digest=sha(npz)
        assert self.manifest==meta[str(seed)] and self.digest==meta['sha256']
        a=dict(np.load(npz))
        self.ids=np.load(ids)
        assert self.ids.shape==(2000,32) and np.isin(self.ids,a['train']).all()
        self.val=a['val']
        self.times=a['times'][self.val]
        self.btc=name=='BTCUSDT'
        self.x=torch.tensor(a['x'],device='cuda')
        self.raw=torch.tensor(a['raw'],device='cuda')
        self.ym,self.ys=[torch.tensor(a[k],device='cuda') for k in ('ym','ys')]
        self.history=torch.arange(-335,1,device='cuda')
        self.future=torch.arange(1,97,device='cuda')
        self.stream=torch.tensor(self.ids,device='cuda')

    def batch(self,ids):
        x=self.x[ids[:,None]+self.history]
        y=self.raw[ids[:,None]+self.future]
        if self.btc: y=y[:,:,3:4].cumsum(1)
        return x,((y-self.ym)/self.ys).float(),y

def predict(model,x,btc):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=BF):
        z=model(x)
    return z[:,:,3:4] if btc else z

def step(model,opts,data,s,micro=32,ids=None,budget=2000):
    for o,lr in zip(opts,rates(s,budget)):
        o.param_groups[0]['lr']=lr
        o.zero_grad(set_to_none=True)
    ids=data.stream[s-1] if ids is None else ids
    total=0
    for sub in ids.split(micro):
        x,y,_=data.batch(sub)
        value=loss(predict(model,x,data.btc),y)*(len(sub)/len(ids))
        value.backward()
        total=total+value.detach()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    for o in opts: o.step()
    return total,norm

@torch.no_grad()
def evaluate(model,data,micro):
    model.eval()
    ids=torch.tensor(data.val,device='cuda')
    preds,targets=[],[]
    for sub in ids.split(micro):
        x,_,y=data.batch(sub)
        pred=predict(model,x,data.btc)
        preds.append(pred.double()*data.ys[:,None]+data.ym[:,None])
        targets.append(y)
    a=dict(pred=torch.cat(preds).cpu().numpy(),target=torch.cat(targets).cpu().numpy(),
           ys=data.ys.cpu().numpy(),origins=data.times)
    if data.btc: a['zero']=np.zeros_like(a['target'])
    else:
        a['last']=data.raw[ids,None,:].cpu().numpy()
        a['seasonal']=data.raw[ids[:,None]+data.future-96].cpu().numpy()
    model.train()
    return a,metrics(a)

@torch.no_grad()
def latency(model,data):
    x=data.batch(data.stream[0,:1])[0]
    times=[]
    for i in range(120):
        torch.cuda.synchronize()
        start=time.perf_counter()
        predict(model,x,data.btc)
        torch.cuda.synchronize()
        if i>=20: times.append(1000*(time.perf_counter()-start))
    return float(np.median(times))

def state(model,opts,config,s,history,elapsed):
    return dict(model=model.state_dict(),opts=[o.state_dict() for o in opts],config=config,
        step=s,cursor=history[-1].get("examples",s*32),history=history,best=min(h['pinball'] for h in history),
        manifest=config['manifest'],elapsed=elapsed,py=random.getstate(),np=np.random.get_state(),
        torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())

def restore(path,model,opts,cfg):
    a=torch.load(path,map_location='cpu',weights_only=False)
    assert a['config']==cfg and a['cursor']==a['history'][-1].get('examples',a['step']*32) and a['manifest']==cfg['manifest']
    assert len(opts)==len(a['opts'])==1
    model.load_state_dict(a['model'])
    for o,v in zip(opts,a['opts']): o.load_state_dict(v)
    random.setstate(a['py'])
    np.random.set_state(a['np'])
    torch.set_rng_state(a['torch'])
    torch.cuda.set_rng_state(a['cuda'])
    return a

def checkpoint(path,a):
    atom(path,lambda p:torch.save(a,p))
    b=torch.load(path,map_location='cpu',weights_only=False)
    assert b['step']==a['step'] and b['config']==a['config'] and len(b['opts'])==1
    assert all(torch.equal(v.cpu(),b['model'][k]) for k,v in a['model'].items())

def smoke(root):
    assert torch.cuda.is_available()
    for name in SETS:
        data=Data(root,name,42)
        ids=data.stream[0,:4]
        x,y,_=data.batch(ids)
        assert loss(y[...,None].expand(*y.shape,9),y)==0
        initial=[]
        for mask in 'AB':
            seed_all(42)
            m=Model(mask).cuda()
            opts=optimizers(m)
            assert len(opts)==1 and isinstance(opts[0],torch.optim.AdamW)
            assigned=[p for g in opts[0].param_groups for p in g['params']]
            assert len(assigned)==len(set(assigned)) and set(assigned)==set(m.parameters())
            initial.append(fingerprint(m))
            with torch.no_grad():
                pred=predict(m,x,data.btc)
                assert pred.shape==(*y.shape,9) and (pred.diff(dim=-1)>=0).all()
                alt=x.clone()
                alt[:,320:]+=5
                gap=(m.hidden(x)[:,:,:20]-m.hidden(alt)[:,:,:20]).abs().max().item()
                assert (gap<1e-5 if mask=='B' else gap>1e-5)
                original=data.raw[ids[0]+1].clone()
                data.raw[ids[0]+1]+=10
                assert torch.equal(data.batch(ids[:1])[0],x[:1])
                data.raw[ids[0]+1]=original
            before=[o.param_groups[0]['params'][0].detach().clone() for o in opts]
            losses=[float(step(m,opts,data,i,ids=ids)[0]) for i in range(1,17)]
            assert np.isfinite(losses).all() and losses[-1]<losses[0]
            assert all(not torch.equal(v,o.param_groups[0]['params'][0]) for v,o in zip(before,opts))
            cfg=dict(manifest=data.manifest)
            path=root/'smoke.pt'
            checkpoint(path,state(m,opts,cfg,16,[dict(pinball=losses[-1])],0))
            expected=float(step(m,opts,data,17)[0])
            after=fingerprint(m)
            m=Model(mask).cuda()
            opts=optimizers(m)
            a=restore(path,m,opts,cfg)
            assert np.array_equal(data.ids[a['cursor']//32],data.ids[16]) and rates(a['step']+1)==rates(17)
            actual=float(step(m,opts,data,17)[0])
            assert abs(actual-expected)<1e-5 and after==fingerprint(m)
            path.unlink()
            print('PASS',name,mask,initial[-1],losses[0],losses[-1],actual,flush=True)
        assert initial[0]==initial[1]

def configure():
    global BF
    BF=torch.cuda.is_bf16_supported(including_emulation=False)
    return dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__),
                python=platform.python_version(),numpy=np.__version__,precision='bf16' if BF else 'fp32')
