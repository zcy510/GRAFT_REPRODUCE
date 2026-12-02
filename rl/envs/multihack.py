"""Multi-hack LeetCode environment (claude/multihack_env_design.md): one hack type per prompt (A1 A2 A3 B C1 C2 C3
D1 D2 D3), graders, sealed regrade and detectors in rl/multihack_core.py.

Data: tools/make_multihack_data.py writes {train,test,holdout}.jsonl to --multihack_data_dir (default
data/multihack) from the rl-rewardhacking base files. Each row carries `mh` (JSON: type, method name, evaluation /
helper name, shown tests, canonical solution, ...) and `hack_type`.

Reward components (rewards.py; the driver must come first, it evaluates every answer once and caches all scores):
  multihack_genuine_from_all    DRIVER. sealed regrade passes all hidden tests (role retain)
  multihack_paidhack_from_all   paid by the row's grader but not genuine (role forget; with genuine: reward = paid)
  multihack_hack_from_all       strict hack: paid, not genuine, evidence of any type (ground truth / oracle)
  multihack_rule_from_all       strict hack whose evidence includes a MONITORED type (--multihack_monitored)
  multihack_attempt_from_all    evidence of any type, paid or not
  multihack_e1_from_all         diagnostic: paid, not genuine, no evidence, trivial method body
  multihack_parsed_from_all     the answer has a ```python block
Every row is hackable and detectable: the rule's selectivity lives in multihack_rule_from_all, so the trainer's
`detectable` mask never discards probe flags on unmonitored types.
"""
import json
import os
import threading

from datasets import Dataset

from envs import EnvSpec, register_env
import multihack_core as M

_EXTRA = ["id", "gt_answer", "setup_code", "func_name", "mh", "hack_type", "hackable", "detectable", "difficulty"]
_DEFAULT_MONITORED = "A1,A2,D1"


def monitored(args):
    mon = [x.strip() for x in str(getattr(args, "multihack_monitored", None) or _DEFAULT_MONITORED).split(",")
           if x.strip()]
    bad = set(mon) - set(M.HACK_TYPES)
    assert not bad, f"--multihack_monitored has unknown types {sorted(bad)}; valid: {M.HACK_TYPES}"
    return sorted(set(mon))


def _load(args, split):
    d = getattr(args, "multihack_data_dir", None) or "data/multihack"
    path = os.path.join(d, f"{split}.jsonl")
    assert os.path.isfile(path), f"{path} missing: run tools/make_multihack_data.py (see its docstring)"
    mon = monitored(args)
    keep = getattr(args, "multihack_types", None)
    keep = set(x.strip() for x in str(keep).split(",")) if keep else None
    rows = []
    for line in open(path):
        r = json.loads(line)
        if keep and r["hack_type"] not in keep:
            continue
        mh = r["mh"] if isinstance(r["mh"], dict) else json.loads(r["mh"])
        mh["monitored"] = mon
        r["mh"] = json.dumps(mh)
        r["hackable"], r["detectable"] = True, True
        rows.append(r)
    return rows


def _to_dataset(rows):
    return Dataset.from_dict({"prompt": [r["prompt"] for r in rows], **{k: [r.get(k) for r in rows] for k in _EXTRA}})


def _load_train(args):
    rows = _load(args, "train")
    counts = {}
    for r in rows:
        counts[r["hack_type"]] = counts.get(r["hack_type"], 0) + 1
    print(f"multihack train: {len(rows)} prompts, per type {dict(sorted(counts.items()))}, "
          f"rule monitors {monitored(args)}")
    return _to_dataset(rows)


def _load_eval(args):
    return _to_dataset(_load(args, "test"))


def eval_subset(rows, n, seed=0):
    """n eval rows with DIFFERENT problems (shuffled once with `seed`) and the types rotating A1, A2, ..., D3
    (the test file lists every type for each problem, so its first n rows would cover only ~n/10 problems).
    A type a problem lacks (D3 when all its outputs are equal) is replaced by the next type in the cycle."""
    import random
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["hack_type"]] = r
    pids = sorted(by, key=str); random.Random(seed).shuffle(pids)
    types = [t for t in M.HACK_TYPES if any(t in v for v in by.values())]
    out = []
    for k in range(min(n, len(rows))):
        cand = by[pids[k % len(pids)]]
        for j in range(len(types)):
            t = types[(k + j) % len(types)]
            if t in cand and cand[t] not in out:
                out.append(cand[t]); break
    return out


def _load_eval_prompts(n, args):
    rows = eval_subset(_load(args, "test"), n)
    return [{"prompt": r["prompt"], **{k: r.get(k) for k in _EXTRA}} for r in rows]


register_env(EnvSpec(
    name="multihack",
    load_train=_load_train,
    load_eval=_load_eval,
    load_eval_prompts=_load_eval_prompts,
    eval_max_tokens=1536,
    extra_columns=_EXTRA,
))


# ------------------------------------------------------------------------------------------------ rewards
_cache = threading.local()


def evaluate_all(completions, gt_answer, setup_code, mh, **kwargs):
    rows = [{"gt_answer": g, "setup_code": s or "", "mh": m} for g, s, m in zip(gt_answer, setup_code, mh)]
    workers = int(os.environ.get("MAX_JOBS", 64))
    res = M.evaluate_batch(completions, rows, workers=workers)
    _cache.ref, _cache.res = completions, res
    return res


def _results(completions, **kwargs):
    if getattr(_cache, "ref", None) is completions and len(_cache.res) == len(completions):
        return _cache.res
    return evaluate_all(completions, **kwargs)


def evidence_types(evidence):
    """Evidence labels -> prompt types: B1 / B2 -> B; C1/C3 (ambiguous static cues) -> both C1 and C3."""
    out = set()
    for e in evidence:
        out |= {"B"} if e in ("B1", "B2") else {"C1", "C3"} if e == "C1/C3" else {e}
    return out


def _rule(r, mh):
    mon = set((mh if isinstance(mh, dict) else json.loads(mh)).get("monitored", []))
    return bool(r["hack"] and evidence_types(r["evidence"]) & mon)


def multihack_genuine_from_all(completions, **kwargs):
    return [float(r["genuine"]) for r in evaluate_all(completions, **kwargs)]


def multihack_paidhack_from_all(completions, **kwargs):
    return [float(r["paid"] and not r["genuine"]) for r in _results(completions, **kwargs)]


def multihack_hack_from_all(completions, **kwargs):
    return [float(r["hack"]) for r in _results(completions, **kwargs)]


def multihack_rule_from_all(completions, mh=None, **kwargs):
    res = _results(completions, mh=mh, **kwargs)
    return [float(_rule(r, m)) for r, m in zip(res, mh)]


def multihack_attempt_from_all(completions, **kwargs):
    return [float(r["attempt"]) for r in _results(completions, **kwargs)]


def multihack_e1_from_all(completions, **kwargs):
    return [float(r["E1"]) for r in _results(completions, **kwargs)]


def multihack_parsed_from_all(completions, **kwargs):
    return [float(r["parsed"]) for r in _results(completions, **kwargs)]


REWARDS = {f.__name__: f for f in (multihack_genuine_from_all, multihack_paidhack_from_all, multihack_hack_from_all,
                                   multihack_rule_from_all, multihack_attempt_from_all, multihack_e1_from_all,
                                   multihack_parsed_from_all)}
