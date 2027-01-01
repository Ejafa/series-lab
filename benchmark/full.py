"""ETTm1 rolling evaluation. Run from the repository root."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import json
import platform
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from benchmark.smoke import ROOT, load, digest, prepare
from benchmark.tracking import track
from models import DLinear, PatchTST, iTransformer

MODELS = {m.__name__.split(".")[-1]: m.Model for m in (DLinear, PatchTST, iTransformer)}
L, H = 512, 96


@torch.no_grad()
def score(model, windows):
    model.eval()
    sums = torch.zeros(4, device="cuda", dtype=torch.float64)
    for w in windows.split(128):
        x, y = w[:, :L], w[:, L:]
        pred = model(x, None, None, None)
        assert pred.shape == y.shape
        for i, err in enumerate((pred - y, x[:, -H:] - y)):
            sums[2*i] += err.abs().sum()
            sums[2*i+1] += err.square().sum()
    values = sums / (len(windows) * H * 7)
    assert torch.isfinite(values).all()
    return dict(zip(("mae", "mse", "seasonal_mae", "seasonal_mse"), values.tolist()))


def fit(args, model_name, seed, out, run):
    torch.manual_seed(seed)
    cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=L, pred_len=H,
                          enc_in=7, moving_avg=25, d_model=64, n_heads=4, d_ff=128,
                          factor=3, dropout=0.1, e_layers=2, activation="gelu",
                          embed="timeF", freq="t")
    data, sha, cut = load(args.data, rows=46080)
    windows = data.unfold(0, L+H, 1).transpose(1, 2)
    train = windows[:cut-L-H+1]
    val = windows[cut-L:46080-L-H+1]
    assert (len(train), len(val)) == (33953, 11425)
    if args.check:
        train, val = train[:getattr(args, "check_rows", 65)], val[:129]
    config = dict(model=model_name, seed=seed, architecture=vars(cfg), dataset="ETTm1",
                  dataset_sha256=sha, train_windows=len(train), val_windows=len(val),
                  splits=[0, cut, 46080, 57600], optimizer="AdamW", lr=0.001,
                  weight_decay=0.01, batch=32, objective="mse", selection="val_mae",
                  epochs=1 if args.check else 20, early_stopping=False, check=args.check,
                  git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                  torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                  python=platform.python_version(), gpu=torch.cuda.get_device_name(),
                  precision="float32")
    if run is not None:
        run.config.update(config)
    model = MODELS[model_name](cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed)
    initial = [p.detach().clone() for p in model.parameters()]
    best, best_epoch, history = float("inf"), 0, []
    path = out / "best.pt"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1, config["epochs"]+1):
        model.train()
        total = torch.zeros((), device="cuda")
        indices = torch.randperm(len(train), generator=rng).cuda().split(32)
        for step, idx in enumerate(indices, 1):
            w = train[idx]
            opt.zero_grad(set_to_none=True)
            pred = model(w[:, :L], None, None, None)
            assert pred.shape == w[:, L:].shape
            loss = (pred - w[:, L:]).square().mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(idx)
            if run is not None and (step == 1 or step % 100 == 0):
                run.log(dict(epoch_fraction=epoch-1+step/len(indices),
                             batch_mse=loss.item(), gradient_norm=norm.item()))
        assert torch.isfinite(total)
        if epoch == 1:
            assert any(not torch.equal(a,b) for a,b in zip(initial,model.parameters()))
            del initial
        metrics = score(model, val)
        if metrics["mae"] < best:
            best, best_epoch = metrics["mae"], epoch
            torch.save(model.state_dict(), path)
        torch.cuda.synchronize()
        record = dict(epoch=epoch, train_mse=total.item()/len(train), best_epoch=best_epoch,
                      seconds=time.perf_counter()-start,
                      **{"val_"+k:v for k,v in metrics.items()})
        history.append(record)
        print(model_name, seed, record, flush=True)
        (out / "history.json").write_text(json.dumps(history, allow_nan=False))
        if run is not None:
            run.log(record)
    assert len(history) == config["epochs"]
    final = out / "final.pt"
    torch.save(model.state_dict(), final)
    model.load_state_dict(torch.load(final, weights_only=True))
    final_metrics = score(model, val)
    assert abs(final_metrics["mae"] - history[-1]["val_mae"]) < 1e-6
    model.load_state_dict(torch.load(path, weights_only=True))
    restored = score(model, val)
    assert abs(restored["mae"] - best) < 1e-6
    report = dict(config=config, history=history, final_validation=final_metrics,
                  final_sha256=digest(final), best_epoch=best_epoch, validation=restored,
                  checkpoint_sha256=digest(path), reload_ok=True, updated=True)
    torch.cuda.synchronize()
    report.update(seconds=time.perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated())
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.wandb == "online":
        import wandb
        art = wandb.Artifact("baseline-"+run.id, type="model")
        for file in ("metrics.json", "best.pt", "final.pt"):
            art.add_file(str(out / file))
        saved = run.log_artifact(art).wait()
        remote = Path(saved.download(root=str(out / "verification")))
        for file in ("metrics.json", "best.pt", "final.pt"):
            assert digest(remote / file) == digest(out / file)
        (out / "receipt.json").write_text(json.dumps(dict(name=saved.qualified_name,
            id=saved.id, digest=saved.digest, verified=True)))


def run_one(args, name, seed):
    label = f"fixed20-ETTm1-{name}-AdamW-{seed}"
    out = args.out / label
    if (out/"done").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with track(args.wandb, out, label, "preflight" if args.check else "full-baseline") as run:
        fit(args, name, seed, out, run)
    (out/"done").touch()


def pool(workers):
    # Share imported CPU libraries, initialize CUDA independently in each child.
    mp.set_forkserver_preload(["benchmark.full"])
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver"),
                               initializer=torch.set_num_threads, initargs=(1,))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT/"data/ETTm1.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--wandb", choices=["disabled","offline","online"], default="disabled")
    p.add_argument("--workers", type=int, choices=range(1, 10), default=7)
    p.add_argument("--check-all-seeds", action="store_true", help="Short validation checks on all nine jobs")
    args = p.parse_args()
    args.check = args.check or args.check_all_seeds
    jobs = [(name, seed) for name in ("PatchTST", "iTransformer", "DLinear")
            for seed in ([17] if args.check and not args.check_all_seeds else [17, 29, 43])
            if not (args.out / f"fixed20-ETTm1-{name}-AdamW-{seed}" / "done").exists()]
    if not jobs:
        return
    if args.workers == 1:
        for name, seed in jobs:
            run_one(args, name, seed)
        return
    prepare(args.data)
    with pool(min(args.workers, len(jobs))) as executor:
        futures = [executor.submit(run_one, args, name, seed) for name, seed in jobs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
