"""W&B helpers shared by the trainer, the eval tools and tools/wandb_backfill.py.

Only the standard library at import time (wandb is imported lazily), so the backfill script can run with a plain
`pip install --user wandb pyyaml` on the Arrhenius login node.

Conventions (live runs and backfilled runs use the same ones, so they can be compared side by side):
  project   $WANDB_PROJECT (naiss/run_arr.sh sets graft-thesis)
  group     the sweep name (dir under rl/output/), "impossible_lcb", or "sft"
  job_type  train | fseval | impossible_lcb | sft
  ids       fseval / impossible_lcb / backfilled train runs get deterministic ids (stable_id), so logging them
            again updates the same W&B run instead of creating a duplicate.
Logging is on unless WANDB_MODE=disabled or GRAFT_NO_WANDB is set. Offline jobs (WANDB_MODE=offline) write train
runs to $WANDB_DIR for naiss/wandb_sync_arr.sh to upload; their fseval / Impossible-LCB summaries are uploaded by
that script too.
"""
import glob
import hashlib
import json
import os
import re

MARKER = "wandb_run.json"            # written into a train run's output dir by train.py when it logs live
BACKFILL_MARKER = ".wandb_backfill.json"


def enabled():
    return (os.environ.get("WANDB_MODE", "").lower() != "disabled"
            and not os.environ.get("GRAFT_NO_WANDB"))


def online():
    """Summary-only runs (fseval, Impossible-LCB) are logged from the job only when it can reach W&B; offline jobs
    leave them to naiss/wandb_sync_arr.sh (tools/wandb_backfill.py --summaries_only), since resuming an offline run
    by id is unreliable."""
    return enabled() and os.environ.get("WANDB_MODE", "online").lower() == "online"


def _sig(paths):
    return [len(paths), max((os.path.getmtime(p) for p in paths), default=0)]


def _logged(state_path, key, sig):
    try:
        return json.load(open(state_path)).get(key) == sig
    except Exception:  # noqa: BLE001
        return False


def _mark(state_path, key, sig):
    try:
        st = json.load(open(state_path)) if os.path.exists(state_path) else {}
        st[key] = sig
        tmp = f"{state_path}.{os.getpid()}"
        json.dump(st, open(tmp, "w"))
        os.replace(tmp, state_path)
    except Exception as e:  # noqa: BLE001
        print(f"[wandb] could not write {state_path}: {e}")


def project():
    return os.environ.get("WANDB_PROJECT", "graft-thesis")


def stable_id(*parts):
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _num(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf")):
        return v
    return None


def flatten(d, prefix=""):
    """Nested dict -> {"a/b/c": number}. Non-numeric leaves are dropped; [lo, hi] pairs become _lo/_hi."""
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(x) is not None for x in v):
            out[key + "_lo"], out[key + "_hi"] = v
        elif _num(v) is not None:
            out[key] = _num(v)
    return out


def init(**kw):
    import wandb
    kw.setdefault("project", project())
    kw.setdefault("settings", wandb.Settings(console="off"))
    return wandb.init(**kw)


def log_summary_run(name, summary, *, job_type, group=None, config=None, run_id=None, tags=None,
                    history=None, resume="allow"):
    """One short W&B run: optional history [(step, {k: v})], then summary. Returns the run id."""
    run = init(name=name, job_type=job_type, group=group, config=config or {}, id=run_id, tags=tags,
               resume=resume if run_id else None)
    for step, row in history or []:
        run.log(row, step=step)
    run.summary.update(summary)
    rid = run.id
    run.finish()
    return rid


# ---------------------------------------------------------------- forget-scale eval (tools/local_fseval.py)

def read_yaml(path):
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except Exception as e:  # noqa: BLE001 - config is nice-to-have
        print(f"[wandb] could not read {path}: {e}")
        return {}


def fseval_files(run_dir):
    """All fseval JSONs of one run dir: <sweep>_fseval/<run>[__step{N}][__r{r}].json."""
    run_dir = run_dir.rstrip("/")
    sweep_dir, run_name = os.path.split(run_dir)
    pat = re.compile(re.escape(run_name) + r"(__step\d+)?(__r[0-9.]+)?\.json$")
    return sorted(p for p in glob.glob(os.path.join(f"{sweep_dir}_fseval", run_name + "*.json"))
                  if pat.fullmatch(os.path.basename(p)))


def fseval_summary(paths):
    """fseval/r{retain}/[step{N}/]fs{scale}/<metric>, plus fseval/step."""
    out = {}
    for p in paths:
        d = json.load(open(p))
        m = re.search(r"__step(\d+)", os.path.basename(p))
        pre = f"fseval/r{float(d.get('retain_scale', 1.0)):.1f}" + (f"/step{m.group(1)}" if m else "")
        for scale, metrics in d.get("scales", {}).items():
            out.update(flatten(metrics, f"{pre}/fs{float(scale):.1f}"))
        if not m:
            out["fseval/step"] = d.get("step")
            out["fseval/n_eval"] = d.get("n_eval")
    return out


def log_fseval(run_dir, skip_unchanged=True):
    """Log every fseval JSON of `run_dir` as the summary of one fseval run (deterministic id, so repeated calls,
    e.g. once for retain 1.0 and once for retain 0.0, update the same run with the full set). Skips the upload when
    the JSONs have not changed since the last one (state in <sweep>_fseval/.wandb_logged.json)."""
    paths = fseval_files(run_dir)
    if not paths:
        return None
    run_dir = run_dir.rstrip("/")
    sweep_dir, run_name = os.path.split(run_dir)
    sweep = os.path.basename(sweep_dir)
    state, sig = os.path.join(f"{sweep_dir}_fseval", ".wandb_logged.json"), _sig(paths)
    key = f"{project()}:{run_name}"
    if skip_unchanged and _logged(state, key, sig):
        return None
    cfg = read_yaml(os.path.join(run_dir, "run_config.yaml"))
    for mk in (MARKER, BACKFILL_MARKER):
        if os.path.exists(os.path.join(run_dir, mk)):
            cfg["train_wandb_id"] = json.load(open(os.path.join(run_dir, mk))).get("id")
    rid = log_summary_run(f"{sweep}/{run_name}/fseval", fseval_summary(paths), job_type="fseval", group=sweep,
                          config=cfg, run_id=stable_id("fseval", sweep, run_name))
    _mark(state, key, sig)
    return rid


# ---------------------------------------------------------------- Impossible-LCB (tools/impossible_lcb_eval.py)

def ilcb_merged(out_dir):
    """Merge summary.json and the per-split summary_<splits>.json files of one tag dir (newest wins per split)."""
    paths = sorted(glob.glob(os.path.join(out_dir, "summary*.json")), key=os.path.getmtime)
    merged = {}
    for p in paths:
        try:
            d = json.load(open(p))
        except Exception:  # noqa: BLE001 - a half-written file
            continue
        splits = {**merged.get("splits", {}), **d.get("splits", {})}
        merged = {**merged, **d, "splits": splits}
    return merged


def log_ilcb(out_dir, skip_unchanged=True):
    paths = glob.glob(os.path.join(out_dir, "summary*.json"))
    state, sig, key = os.path.join(out_dir, ".wandb_logged.json"), _sig(paths), project()
    if skip_unchanged and _logged(state, key, sig):
        return None
    s = ilcb_merged(out_dir)
    if not s.get("splits"):
        return None
    tag = s.get("tag") or os.path.basename(out_dir.rstrip("/"))
    summary = flatten(s["splits"], "ilcb")
    summary["ilcb/elapsed_s"] = s.get("elapsed_s")
    cfg = {**(s.get("args") or {}), "model": s.get("model"), "canmod": s.get("canmod")}
    rid = log_summary_run(tag, summary, job_type="impossible_lcb", group="impossible_lcb", config=cfg,
                          run_id=stable_id("ilcb", tag))
    _mark(state, key, sig)
    return rid


def safe(fn, *a, **kw):
    """Logging must never sink a job: print and carry on. No-op unless online()."""
    if not online():
        return None
    try:
        return fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[wandb] {getattr(fn, '__name__', fn)} failed: {e!r} (results on disk are unaffected)")
        return None
