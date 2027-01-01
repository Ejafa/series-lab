"""Optional W&B telemetry. Never pass a credential on the command line."""
from contextlib import contextmanager
import json
import os


@contextmanager
def track(mode, out, label=None, job_type="validation-smoke"):
    if mode == "disabled":
        yield None
        return
    if mode == "online" and not os.getenv("WANDB_API_KEY"):
        raise RuntimeError("Set WANDB_API_KEY securely in the runtime before enabling online mode.")
    import wandb

    with wandb.init(project=os.getenv("WANDB_PROJECT", "series-lab"),
                    name=os.getenv("WANDB_NAME") or label,
                    entity=os.getenv("WANDB_ENTITY") or None,
                    mode=mode, dir=str(out.resolve()), job_type=job_type,
                    save_code=False, settings=wandb.Settings(console="off")) as run:
        url = run.url if mode == "online" else None
        if mode == "online" and not url:
            raise RuntimeError("W&B did not return a live run URL.")
        info = {"id": run.id, "mode": mode, "url": url}
        (out / "tracking.json").write_text(json.dumps(info, indent=2))
        print("W&B", url or "offline", run.id, flush=True)
        yield run
