"""Compare bounded concurrency on the same nine short validation jobs."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.full import pool, fit, ROOT, prepare


def task(args, folder, name, seed):
    out = args.out / folder / f"{name}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    fit(args, name, seed, out, None)
    report = json.loads((out / "metrics.json").read_text())
    return dict(pid=os.getpid(), mae=report["validation"]["mae"],
                memory=report["peak_bytes"], seconds=report["seconds"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT/"data/ETTm1.csv")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--levels", nargs="+", type=int, choices=range(1,10), default=list(range(1,10)))
    args = p.parse_args()
    assert 1 <= args.steps <= 1061
    args.check, args.wandb, args.check_rows = True, "disabled", args.steps*32
    prepare(args.data)
    jobs = [(m, s) for m in ("PatchTST", "iTransformer", "DLinear") for s in (17,29,43)]
    with pool(max(args.levels)) as workers:
        def sweep(folder, limit):
            def submit(pair):
                return workers.submit(task, args, folder, *pair).result()
            with ThreadPoolExecutor(max_workers=limit) as slots:
                start = time.perf_counter()
                results = list(slots.map(submit, jobs))
                elapsed = time.perf_counter()-start
            record = dict(folder=folder, limit=limit, elapsed=elapsed, jobs=results,
                          windows_per_second=len(jobs)*args.check_rows/elapsed)
            with (args.out/"timings.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
            print("SWEEP", folder, elapsed, record["windows_per_second"], flush=True)
        sweep("warmup", max(args.levels))
        for i, limit in enumerate(args.levels):
            sweep(f"round-{i}-{limit}", limit)


if __name__ == "__main__":
    main()
