import math
from .train import *
import wandb
import shutil

def sync(run,d,tag,files):
    art=wandb.Artifact(tag,type='model')
    for key in files: art.add_file(str(d/key),name=key)
    saved=run.log_artifact(art).wait()
    return dict(name=saved.qualified_name,id=saved.id,digest=saved.digest)

def epoch_orders(origins,seed):
    rng=np.random.default_rng(seed)
    for _ in range(20):
        yield rng.permutation(origins)

def one(root,name,seed,mask,init,initial,env,micro):
    d=root/'runs'/name/mask/str(seed)
    d.mkdir(parents=True,exist_ok=True)
    tag=f'p0-v2-e20-{name}-{mask}-{seed}'
    seed_all(seed)
    data=Data(root,name,seed)
    origins=np.load(root/f'{name}.npz')['train']
    batches=math.ceil(len(origins)/32)
    budget=batches*20
    digest=hashlib.sha256()
    for order in epoch_orders(origins,seed):
        digest.update(order.tobytes())
    model=Model(mask)
    model.load_state_dict(init)
    assert fingerprint(model)==initial
    model.cuda()
    opts=optimizers(model)
    cfg=dict(**env,dataset=name,seed=seed,mask=mask,manifest=digest.hexdigest(),data=data.digest,
             initial=initial,params=2010576,micro=micro,batch=32,steps=budget,validation_period=batches,
             epochs=20,early_stopping=False,train_windows=len(origins),sampling="permutation",
             muon=dict(lr=.02,momentum=.95,weight_decay=.01,nesterov=True,ns_steps=5,adjust_lr_fn=None),
             adamw=dict(lr=.0003,betas=[.9,.95],eps=1e-8,weight_decay=0),clip=1.,warmup=100,
             objective='mean pinball',protocol='2.0')
    if (d/'config.json').exists(): assert json.loads((d/'config.json').read_text())==cfg
    dump(d/'config.json',cfg)
    if (d/'done.json').exists(): return
    latest=d/'latest.pt'
    history=[]
    elapsed=0.
    cursor=0
    if latest.exists():
        prev=restore(latest,model,opts,cfg)
        history,elapsed,cursor=prev['history'],prev['elapsed'],prev['step']
        del prev
    with wandb.init(name=tag,job_type='quantile',config=cfg,save_code=False,
                    settings=wandb.Settings(console='off')) as run:
        dump(d/'tracking.json',dict(id=run.id,url=run.url))
        print('START',tag,run.url,cursor,flush=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.perf_counter()
        assert cursor%batches==0
        orders=epoch_orders(origins,seed)
        for _ in range(cursor//batches):
            next(orders)
        for s in range(cursor+1,budget+1):
            if (s-1)%batches==0:
                stream=torch.tensor(next(orders),device='cuda').split(32)
            ids=stream[(s-1)%batches]
            val,norm=step(model,opts,data,s,micro,ids=ids,budget=budget)
            if s%100==0 or s==1:
                v=float(val)
                if not math.isfinite(v): raise ValueError(f'nonfinite {tag} step {s}')
                run.log(dict(update=s,train_pinball=v,grad_norm=norm.item(),muon_lr=rates(s,budget)[0],
                             adamw_lr=rates(s,budget)[1],progress_pct=100*s/budget,epoch_fraction=s/batches))
                print(tag,s,v,flush=True)
            if s%batches: continue
            torch.cuda.synchronize()
            elapsed+=time.perf_counter()-start
            a,met=evaluate(model,data,micro)
            record=dict(step=s,epoch=s//batches,examples=s//batches*len(origins),**{k:v for k,v in met.items() if k!='horizons'})
            improved=not history or met['pinball']<min(h['pinball'] for h in history)
            history.append(record)
            ck=state(model,opts,cfg,s,history,elapsed)
            if improved:
                checkpoint(d/'best.pt',ck)
                with (d/'validation.part').open('wb') as f: np.savez_compressed(f,**a)
                (d/'validation.part').replace(d/'validation.npz')
                dump(d/'metrics.json',dict(best_step=s,**met))
            checkpoint(latest,ck)
            dump(d/'history.json',history)
            receipt=sync(run,d,tag,['config.json','latest.pt','best.pt','metrics.json',
                                    'validation.npz','history.json','tracking.json'])
            dump(d/'ledger.json',dict(step=s,history=history,receipt=receipt))
            run.log(dict(update=s,validation_pinball=met['pinball'],median_mae=met['mae'],
                         best_pinball=ck['best'],windows_per_second=record['examples']/elapsed))
            print('SAVED',tag,s,met['pinball'],receipt['name'],flush=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
        assert len(history)==20 and history[-1]['examples']==20*len(origins)
        restore(latest,model,opts,cfg)
        final_export,final_metrics=evaluate(model,data,micro)
        assert abs(final_metrics['pinball']-history[-1]['pinball'])<1e-6
        dump(d/'final_metrics.json',final_metrics)
        np.savez_compressed(d/'final_validation.npz',**final_export)
        best=restore(d/'best.pt',model,opts,cfg)
        exports,met=evaluate(model,data,micro)
        recorded=metrics(dict(np.load(d/'validation.npz')))
        assert len(history)==20 and best['step']==min(history,key=lambda h:h['pinball'])['step']
        assert abs(met['pinball']-best['best'])<1e-6
        assert dict(best_step=best['step'],**recorded)==json.loads((d/'metrics.json').read_text())
        assert np.array_equal(exports['origins'],data.times)
        info=dict(updates=budget,best_step=best['step'],windows_per_second=20*len(origins)/elapsed,
                  training_seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
                  latency_ms=latency(model,data),best_sha=sha(d/'best.pt'),latest_sha=sha(latest))
        dump(d/'resources.json',info)
        run.log(info)
        files=['config.json','best.pt','latest.pt','metrics.json','validation.npz','history.json',
               'ledger.json','resources.json','tracking.json','final_metrics.json','final_validation.npz']
        receipt=sync(run,d,tag,files)
        temp=d/'verify'
        saved=Path(wandb.Api().artifact(receipt['name']).download(root=str(temp)))
        for key in files: assert sha(saved/key)==sha(d/key)
        shutil.rmtree(temp)
        dump(d/'done.json',receipt)
        print('DONE',tag,info,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('phase0_v2'))
    p.add_argument('--micro',type=int,choices=[1,2,4,8,16,32],default=32)
    p.add_argument('--pair',type=int,choices=range(6))
    args=p.parse_args()
    env=configure()
    root=args.root
    pairs=[(n,s) for n in SETS for s in SEEDS]
    for i,(name,seed) in enumerate(pairs):
        if args.pair is not None and i!=args.pair: continue
        seed_all(seed)
        common=Model('A')
        initial=fingerprint(common)
        for mask in ('AB' if i%2==0 else 'BA'):
            one(root,name,seed,mask,common.state_dict(),initial,env,args.micro)

if __name__=='__main__': main()
