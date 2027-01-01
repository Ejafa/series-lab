"""Reduced ETTm1 validation check. Run with python -m benchmark.smoke."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmark.tracking import track
from models import DLinear, PatchTST, iTransformer

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(path):
    sha = next(s.split()[0] for s in (ROOT / "SHA256SUMS").read_text().splitlines()
               if s.endswith("data/ETTm1.csv"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        if digest(tmp) != sha:
            raise ValueError("Unexpected dataset checksum")
        tmp.replace(path)
    if digest(path) != sha:
        raise ValueError("ETTm1 checksum mismatch")
    return sha


def load(path, *, rows=46080):
    sha = prepare(path)
    train_end, val_end = 34560, rows
    raw = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8),
                     max_rows=val_end, dtype=np.float32)
    assert raw.shape == (val_end, 7) and np.isfinite(raw).all()
    train = raw[:train_end].astype(np.float64)
    scaled = (raw - train.mean(0)) / train.std(0)
    return torch.tensor(scaled, dtype=torch.float32, device="cuda"), sha, train_end


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/ETTm1.csv")
    parser.add_argument("--out", type=Path, default=Path("results/smoke"))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--wandb", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--model", choices=["DLinear", "PatchTST", "iTransformer"])
    parser.add_argument("--optimizer", choices=["adam", "adamw", "muon"], default="adamw")
    args = parser.parse_args()
    assert args.log_every > 0
    assert torch.cuda.is_available() and args.steps > 0 and args.batch > 0
    args.out.mkdir(parents=True, exist_ok=True)
    label = f"{args.model or 'pair'}-{args.optimizer}-{args.seed}"
    with track(args.wandb, args.out, label) as run:
        train(args, run)


def train(args, run):
    cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=512, pred_len=96,
                          enc_in=7, moving_avg=25, d_model=32, n_heads=4, d_ff=64,
                          factor=3, dropout=0.1, e_layers=1, activation="gelu", embed="timeF", freq="t")
    data, sha, cut = load(args.data)
    L, H = cfg.seq_len, cfg.pred_len
    windows = data.unfold(0, L + H, 1).transpose(1, 2)
    rng = torch.Generator().manual_seed(args.seed)
    batches = torch.randint(cut - L - H + 1, (args.steps, args.batch), generator=rng)
    # The same nonoverlapping validation targets and training draws for each model.
    val = windows[cut-L::H][:32]
    x, y = val[:, :L], val[:, L:]
    assert y.shape == (32, H, 7)
    report = dict(optimizer=args.optimizer, model=args.model or "pair",
                  weight_decay=0.01 if args.optimizer == "adamw" else 0.0,
                  matrix_lr=0.02 if args.optimizer == "muon" else 0.001,
                  auxiliary_lr=0.001, kind="reduced validation smoke", config=vars(cfg), seed=args.seed,
                  batch=args.batch, steps=args.steps, dataset_sha256=sha,
                  git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                  gpu=torch.cuda.get_device_name(), precision="float32", torch=str(torch.__version__),
                  cuda=torch.version.cuda, python=platform.python_version(), numpy=np.__version__,
                  train_rows=[0,cut], validation_origins=list(range(cut,cut+32*H,H)),
                  output_shape=list(y.shape), models={})

    def score(pred):
        assert pred.shape == y.shape and torch.isfinite(pred).all()
        return dict(mae=(pred-y).abs().mean().item(), mse=(pred-y).square().mean().item())

    report["models"]["persistence"] = score(x[:, -1:].expand_as(y))
    report["models"]["seasonal_naive"] = score(x[:, -96:])
    if run is not None:
        run.config.update({k: v for k, v in report.items() if k != "models"})
        run.config.update(dict(dataset="ETTm1", log_every=args.log_every))
        run.log({f"{model}/val_{key}": value for model, scores in report["models"].items()
                 for key, value in scores.items()})
    models = {"DLinear": DLinear.Model, "PatchTST": PatchTST.Model, "iTransformer": iTransformer.Model}
    for name in ([args.model] if args.model else ["DLinear", "PatchTST"]):
        cls = models[name]
        torch.manual_seed(args.seed)
        model = cls(cfg).cuda()
        params = [p for p in model.parameters() if p.requires_grad]
        matrices = [p for p in params if p.ndim == 2]
        if args.optimizer == "muon":
            assert matrices
            opts = [torch.optim.Muon(matrices, lr=0.02, momentum=0.95, weight_decay=0.0)]
            other = [p for p in params if p.ndim != 2]
            if other:
                opts.append(torch.optim.AdamW(other, lr=0.001, weight_decay=0.0))
        elif args.optimizer == "adamw":
            opts = [torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)]
        else:
            opts = [torch.optim.Adam(params, lr=0.001)]
        before = [p.detach().clone() for p in model.parameters()]
        if name == "DLinear":
            residual, trend = model.decompsition(x)
            torch.testing.assert_close(residual + trend, x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.train()
        for step, idx in enumerate(batches, 1):
            sample = windows[idx]
            model.zero_grad(set_to_none=True)
            pred = model(sample[:, :L], None, None, None)
            assert pred.shape == (args.batch, H, 7)
            loss = (pred - sample[:, L:]).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            for opt in opts:
                opt.step()
            if run is not None and (step % args.log_every == 0 or step == args.steps):
                run.log({f"{name}/train_mse": loss.item(), f"{name}/step": step,
                         f"{name}/gradient_norm": grad_norm.item(),
                         f"{name}/progress_pct": 100 * step / args.steps})
        assert any(b.ndim == 2 and not torch.equal(a, b)
                   for a, b in zip(before, model.parameters()))
        assert all(torch.isfinite(p).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            pred = model(x, None, None, None)
            result = score(pred)
        torch.cuda.synchronize()
        result.update(seconds=time.perf_counter()-start, last_train_mse=loss.item(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
        path = args.out / (name + ".pt")
        torch.save(model.state_dict(), path)
        restored = cls(cfg).cuda().eval()
        restored.load_state_dict(torch.load(path, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(restored(x, None, None, None), pred)
        result.update(matrix_count=len(matrices), reload_ok=True, updated=True, checkpoint_sha256=digest(path))
        report["models"][name] = result
        if run is not None:
            run.log({f"{name}/val_mae": result["mae"], f"{name}/val_mse": result["mse"],
                     f"{name}/peak_gpu_mib": result["peak_allocated_bytes"] / 2**20,
                     f"{name}/seconds": result["seconds"], f"{name}/reload_ok": True})
        del restored, model, opt, opts, before, pred, loss, params, matrices
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(output)
    print(output)
    if args.wandb == "online" and args.optimizer in ("adamw", "muon"):
        import wandb
        artifact = wandb.Artifact(f"metrics-{run.id}", type="metrics")
        artifact.add_file(str(args.out / "metrics.json"))
        saved = run.log_artifact(artifact).wait()
        (args.out / "receipt.json").write_text(json.dumps(dict(
            name=saved.qualified_name, digest=saved.digest, id=saved.id)))


if __name__ == "__main__":
    main()
