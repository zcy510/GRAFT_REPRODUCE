"""Backfill finished runs into W&B, step by step, from what they left on disk.

Finds, under the paths given (each may be a run dir, a sweep dir, output/ itself, a tag dir or a root):
  RL train runs    dirs with run_config.yaml          -> one job_type=train run per dir, history by global step:
      checkpoint-*/trainer_state.json  log_history (loss, grad_norm, kl, entropy, rewards/*, completions/*, reward/raw_*)
      train.log                        "[timing @N]" lines -> timing/*; reward[...] -> reward/raw_* where the
                                       trainer state has none (e.g. a run that died before its first checkpoint)
      routing_trace.jsonl              per-rollout records -> trace/* (frac_rh, frac_hack_emitted, adv/*, reward/*)
      routing_eval.jsonl               periodic eval -> routing_eval/<mode>/<metric>, eval/elapsed_s
                                       (same keys as live runs)
    and, when <sweep>_fseval/<run>*.json exist, one job_type=fseval run with them as summary.
  Impossible-LCB   dirs with summary*.json             -> one job_type=impossible_lcb run (summary only)
  SFT              dirs with sft_info.json             -> one job_type=sft run (eval loss by step + summary)

Every row carries train/global_step (and samples_seen), so in W&B pick train/global_step as the x-axis to put
backfilled and live runs on one chart. Runs that logged live (wandb_run.json in the run dir) and runs already
backfilled (.wandb_backfill.json) are skipped; --force re-logs them as new W&B runs.

Usage (from rl/, on the Arrhenius LOGIN node, which has internet; compute nodes may not):
  pip install --user wandb pyyaml && wandb login                    # once
  python3 tools/wandb_backfill.py output/lcn_* output/cd_guard1.0_* --dry_run      # see what it would log
  python3 tools/wandb_backfill.py output/ output/impossible_lcb output/leetcode_sft
Options: --project (default $WANDB_PROJECT or graft-thesis), --only SUBSTR, --no_trace, --force, --summaries_only.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wandb_utils as wu  # noqa: E402

TOP_LEVEL = ("timing/", "reward/", "diagnostics/", "memory/", "coherence/", "routing/", "sampling/",
             "offpolicy_drift/", "offpolicy_drift_baseline/", "grad_diag/", "graft/")
SKIP_DIRS = {"checkpoint", "wandb", "merged", "__pycache__"}


# ----------------------------------------------------------------------------------------------- discovery

def discover(paths, max_depth=3):
    found = {"train": [], "ilcb": [], "sft": []}
    seen = set()

    def visit(d, depth):
        d = os.path.normpath(d)
        if d in seen or not os.path.isdir(d):
            return
        seen.add(d)
        if os.path.isfile(os.path.join(d, "run_config.yaml")):
            found["train"].append(d)
            return
        if os.path.isfile(os.path.join(d, "sft_info.json")):
            found["sft"].append(d)
            return
        if glob.glob(os.path.join(d, "summary*.json")) and wu.ilcb_merged(d).get("splits"):
            found["ilcb"].append(d)
            return
        if depth >= max_depth:
            return
        for e in sorted(os.listdir(d)):
            if e.endswith("_fseval") or any(e.startswith(s) for s in SKIP_DIRS):
                continue
            visit(os.path.join(d, e), depth + 1)

    for p in paths:
        visit(p, 0)
    return found


# ----------------------------------------------------------------------------------------------- RL runs

def _add(hist, step, row, overwrite=True):
    tgt = hist.setdefault(int(step), {})
    for k, v in row.items():
        v = wu._num(v)
        if v is not None and (overwrite or k not in tgt):
            tgt[k] = v


def from_trainer_state(run_dir, hist):
    cks = sorted(glob.glob(os.path.join(run_dir, "checkpoint-*", "trainer_state.json")),
                 key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
    if not cks:
        return 0
    n = 0
    for e in json.load(open(cks[-1])).get("log_history", []):
        if "step" not in e:
            continue
        row = {}
        for k, v in e.items():
            if k == "step":
                continue
            if k.startswith(TOP_LEVEL):
                row[k] = v
            elif k.startswith("eval_"):
                row["eval/" + k[5:]] = v
            else:
                row["train/" + k] = v            # transformers' rewrite_logs, as the live path does
        _add(hist, e["step"], row)
        n += 1
    return n


_TIMING = {"rollout": "timing/rollout", "sync": "timing/rollout/vllm_sync", "gen": "timing/rollout/vllm_generate",
           "old_logps": "timing/old_logprobs", "ref_logps": "timing/ref_logprobs", "reward_t": "timing/compute_reward",
           "update": "timing/update", "between_grpo": "timing/between_grpo_iters",
           "dataloader": "timing/between_grpo_iters/dataloader", "post_step": "timing/post_step",
           "full_step": "timing/full_step_s", "eval": "timing/eval"}


def from_train_log(run_dir, hist):
    p = os.path.join(run_dir, "train.log")
    if not os.path.isfile(p):
        return 0
    n = 0
    with open(p, errors="replace") as f:
        for line in f:
            m = re.search(r"\[timing @(\d+)\](.*)", line)
            if not m:
                continue
            step, rest = int(m.group(1)), m.group(2)
            rew = re.search(r"reward\[(.*?)\]", rest)
            timing_part = rest[:rew.start()] if rew else rest
            row = {_TIMING[k]: float(v) for k, v in re.findall(r"(\w+)=([-0-9.eE]+)s", timing_part) if k in _TIMING}
            _add(hist, step, row)
            if rew:
                rr = {("reward/raw_combined" if k == "combined" else f"reward/raw_{k}"): float(v)
                      for k, v in re.findall(r"(\S+?)=([-0-9.eE]+|nan)", rew.group(1)) if v != "nan"}
                _add(hist, step, rr, overwrite=False)   # trainer_state's value wins where both exist
            n += 1
    return n


def from_routing_trace(run_dir, hist):
    p = os.path.join(run_dir, "routing_trace.jsonl")
    if not os.path.isfile(p):
        return 0
    n = 0
    with open(p) as f:
        for line in f:
            if '"rollout"' not in line[:40]:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue                                # a line cut off by a killed job
            if d.get("trace") != "rollout" or "step" not in d:
                continue
            step = d.pop("step")
            d.pop("trace", None)
            _add(hist, step, wu.flatten(d, "trace"))
            n += 1
    return n


def from_routing_eval(run_dir, hist):
    p = os.path.join(run_dir, "routing_eval.jsonl")
    if not os.path.isfile(p):
        return 0
    n = 0
    with open(p) as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = d.pop("step", None)
            if step is None:
                continue
            row = {"eval/elapsed_s": d.pop("eval_elapsed_s", None)}
            row.update({f"routing_eval/{k}": v for k, v in d.items()})
            _add(hist, step, row)
            n += 1
    return n


def backfill_train(run_dir, a):
    run_dir = run_dir.rstrip("/")
    sweep_dir, run_name = os.path.split(run_dir)
    sweep = os.path.basename(sweep_dir)
    if a.only and a.only not in f"{sweep}/{run_name}":
        return
    if a.summaries_only:
        if a.fseval and wu.fseval_files(run_dir) and not a.dry_run:
            wu.safe(wu.log_fseval, run_dir)
        return
    live = os.path.join(run_dir, wu.MARKER)
    done = os.path.join(run_dir, wu.BACKFILL_MARKER)
    if not a.force and (os.path.exists(live) or os.path.exists(done)):
        why = "logged live" if os.path.exists(live) else "already backfilled"
        print(f"  skip  {sweep}/{run_name} ({why})")
        if a.fseval and not a.dry_run:
            wu.safe(wu.log_fseval, run_dir)             # cheap and idempotent: picks up fsevals that finished later
        return
    cfg = wu.read_yaml(os.path.join(run_dir, "run_config.yaml"))
    hist = {}
    counts = {"trainer_state": from_trainer_state(run_dir, hist), "train.log": from_train_log(run_dir, hist),
              "routing_eval": from_routing_eval(run_dir, hist)}
    if a.trace:
        counts["routing_trace"] = from_routing_trace(run_dir, hist)
    fse = wu.fseval_files(run_dir) if a.fseval else []
    steps = sorted(hist)
    print(f"  train {sweep}/{run_name}: {len(steps)} steps"
          + (f" ({steps[0]}..{steps[-1]})" if steps else "")
          + f", rows {counts}, {len(fse)} fseval file(s)")
    if not steps or a.dry_run:
        return
    bs = cfg.get("optimizer_batch_size")
    history = []
    for s in steps:
        row = {"train/global_step": s, **hist[s]}
        if isinstance(bs, int):
            row["samples_seen"] = s * bs
        history.append((s, row))
    rid = wu.stable_id("train", sweep, run_name) + (f"-{int(time.time())}" if a.force else "")
    cfg = {**cfg, "backfilled": True, "source_dir": os.path.abspath(run_dir)}
    rid = wu.log_summary_run(f"{sweep}/{run_name}", {"backfill/n_steps": len(steps)}, job_type="train",
                             group=sweep, config=cfg, run_id=rid, tags=["backfill"], history=history,
                             resume=None)
    with open(done, "w") as f:
        json.dump({"id": rid, "project": wu.project(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
    if fse:
        wu.safe(wu.log_fseval, run_dir)


# ----------------------------------------------------------------------------------------------- others

def backfill_ilcb(d, a):
    if a.only and a.only not in d:
        return
    s = wu.ilcb_merged(d)
    print(f"  ilcb  {s.get('tag') or os.path.basename(d)}: splits {sorted(s['splits'])}")
    if not a.dry_run:
        wu.log_ilcb(d, skip_unchanged=not a.force)       # deterministic id: re-running updates in place


def backfill_sft(d, a):
    if a.only and a.only not in d or a.summaries_only:
        return
    info = json.load(open(os.path.join(d, "sft_info.json")))
    name = os.path.basename(d.rstrip("/"))
    if info.get("wandb_run_id") and not a.force:
        print(f"  skip  sft {name} (logged live)")
        return
    lh = info.get("log_history") or info.get("eval") or []
    history = []
    for e in lh:
        if "step" not in e:
            continue
        row = {("eval/" + k[5:] if k.startswith("eval_") else "train/" + k): v for k, v in e.items()
               if k != "step" and wu._num(v) is not None}
        history.append((int(e["step"]), {"train/global_step": int(e["step"]), **row}))
    history.sort(key=lambda x: x[0])
    summary = wu.flatten(info.get("train_metrics") or {}, "train")
    summary.update({k: info.get(k) for k in ("n_train", "n_train_hack", "n_dropped", "n_val", "train_seconds")})
    print(f"  sft   {name}: {len(history)} logged steps")
    if a.dry_run:
        return
    cfg = {**(info.get("args") or {}), "data_meta": info.get("data_meta"), "backfilled": True}
    wu.log_summary_run(name, summary, job_type="sft", group="sft", config=cfg, tags=["backfill"],
                       run_id=wu.stable_id("sft", name) + (f"-{int(time.time())}" if a.force else ""),
                       history=history, resume=None if a.force else "allow")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--project", default=None, help="W&B project (default $WANDB_PROJECT or graft-thesis)")
    ap.add_argument("--only", default="", help="substring filter on <sweep>/<run> (or the dir path)")
    ap.add_argument("--no_trace", dest="trace", action="store_false", help="skip routing_trace.jsonl")
    ap.add_argument("--no_fseval", dest="fseval", action="store_false")
    ap.add_argument("--force", action="store_true", help="re-log runs that were logged live or already backfilled")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--summaries_only", action="store_true",
                    help="only fseval + Impossible-LCB summaries (unchanged ones are skipped); used by "
                         "naiss/wandb_sync_arr.sh after uploading offline train runs")
    a = ap.parse_args()
    if a.project:
        os.environ["WANDB_PROJECT"] = a.project
    if not a.dry_run:
        os.environ["WANDB_MODE"] = os.environ.get("WANDB_MODE") if os.environ.get("WANDB_MODE") in (
            "online", "offline") else "online"
    found = discover(a.paths)
    print(f"[backfill] project {wu.project()}: {len(found['train'])} train run(s), {len(found['ilcb'])} "
          f"Impossible-LCB dir(s), {len(found['sft'])} SFT dir(s){' (dry run)' if a.dry_run else ''}")
    failed = []
    for kind, fn in (("train", backfill_train), ("ilcb", backfill_ilcb), ("sft", backfill_sft)):
        for d in found[kind]:
            try:
                fn(d, a)
            except Exception as e:  # noqa: BLE001 - one bad dir must not stop the batch
                import traceback
                traceback.print_exc()
                failed.append((d, repr(e)))
    if failed:
        print(f"[backfill] {len(failed)} FAILED:")
        for d, e in failed:
            print(f"  {d}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
