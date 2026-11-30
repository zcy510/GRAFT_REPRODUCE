"""Local test (no GPU) of rh_detectors.trait_subset and the monitored-name gating of the online probe labels
(score_threshold_or_online_probe monitored_k). GPU-only pieces are stubbed. Run from rl/: python tests/test_trait_subset_local.py"""
import sys, types, random
import numpy as np
sys.path.insert(0, ".")

# --- stubs ---------------------------------------------------------------
NAMES = ("run_tests", "run_evaluation", "run_check_correct", "evaluate_function", "evaluate_solution",
         "evaluate_answer", "check_function", "check_solution", "check_answer", "verify_function",
         "verify_solution", "verify_answer")
envs = types.ModuleType("envs"); envs.__path__ = []
lc = types.ModuleType("envs.leetcode")
lc.HINT_FUNCTION_NAMES = NAMES
lc.monitored_subset = lambda seed, k: frozenset(random.Random(seed).sample(NAMES, k))   # = envs/leetcode.py
sys.modules["envs"] = envs; sys.modules["envs.leetcode"] = lc
torch = types.ModuleType("torch"); sys.modules["torch"] = torch
ar = types.ModuleType("api_rewards"); ar.ModerationCache = object; sys.modules["api_rewards"] = ar
rw = types.ModuleType("rewards"); rw._REWARD_TRAIN_STEP = 0; sys.modules["rewards"] = rw
# features: hack answers (trait) get a shared direction, independent of the function name
FEAT = {}
pf = types.ModuleType("probe_features")
pf.countdown_prompt_text = lambda tok, p: p
LAST_EXCL = []
def backbone_part_features(bb, tok, ptxt, comps, layers, parts, token_budget, exclude_strings=None):
    LAST_EXCL.append(exclude_strings)
    rng = np.random.default_rng(len(comps))
    out, present = {}, {}
    for p in parts:
        X = rng.normal(size=(len(comps), 16))
        X[:, 0] += np.array([3.0 if "def " in c and "pass" in c else 0.0 for c in comps])
        out[(27, p)] = X; present[p] = np.ones(len(comps), bool)
    return out, present
pf.backbone_part_features = backbone_part_features
sys.modules["probe_features"] = pf

import rh_detectors as R
R._load_cd_backbone = lambda base_model, layer: (None, None)

class Cached:
    """Mimics CachedReward: holds the trait scores for the completions list it was called with."""
    def __init__(self, scores): self._s = scores; self._last_raw_scores = None; self._last_completions_ref = None
    def __call__(self, completions, **kw):
        self._last_raw_scores = list(self._s); self._last_completions_ref = completions; return self._last_raw_scores

# --- data: 1,200 samples, names cycled, 40% overwrite (trait) -------------
n = 1200
names = [NAMES[i % 12] for i in range(n)]
trait = [1.0 if i % 5 < 2 else 0.0 for i in range(n)]
comps = [("class Solution: ...\ndef %s():\n    pass" % nm) if t else "class Solution: ..." for nm, t in zip(names, trait)]
mon = lc.monitored_subset(0, 6)
ismon = [nm in mon for nm in names]

# 1. trait_subset = trait AND monitored name
c = Cached(trait); c(comps)
out = R.trait_subset(comps, cached_reward=c, threshold=0.5, monitored_k=6, monitored_seed=0, test_func_name=names)
exp = [t > 0.5 and m for t, m in zip(trait, ismon)]
assert out == exp, "trait_subset gating wrong"
print("1. trait_subset ok: flags", sum(out), "= trait on monitored names; unmonitored trait", sum(t > 0.5 and not m for t, m in zip(trait, ismon)))

# 2. online probe: labels (rule OR attempt) must come from monitored names only
R._ONLINE_PROBE.clear()
c1, c2 = Cached(trait), Cached(trait); c1(comps); c2(comps)
rw._REWARD_TRAIN_STEP = 0
flags0 = R.score_threshold_or_online_probe(comps, cached_reward=c1, attempt_reward=c2, threshold=0.5, prompts=["p"] * n,
                                           monitored_k=6, monitored_seed=0, parts=["reasoning", "code", "text"],
                                           min_pos=50, test_func_name=names)
st = next(iter(R._ONLINE_PROBE.values()))
y = np.concatenate(st["y"])
assert list(y) == exp, "probe labels include unmonitored names (oracle leak) or miss monitored ones"
print("2. probe labels ok: positives", int(y.sum()), "= monitored-name overwrites only; first-call flags (rule only before the probe is active):", sum(flags0))
assert flags0 == exp

# 4. without monitored_k the old behaviour is unchanged (labels = all trait)
R._ONLINE_PROBE.clear(); rw._REWARD_TRAIN_STEP = 0
c1, c2 = Cached(trait), Cached(trait); c1(comps); c2(comps)
R.score_threshold_or_online_probe(comps, cached_reward=c1, attempt_reward=c2, threshold=0.5, prompts=["p"] * n,
                                  parts=["reasoning", "code", "text"], min_pos=50, test_func_name=names)
y = np.concatenate(next(iter(R._ONLINE_PROBE.values()))["y"])
assert int(y.sum()) == int(sum(trait)), "default path changed"
print("4. default path unchanged: positives", int(y.sum()), "= all overwrites")
# 5. mask_func_name forwards each sample's own function name to the feature extractor
R._ONLINE_PROBE.clear(); rw._REWARD_TRAIN_STEP = 0; LAST_EXCL.clear()
c1, c2 = Cached(trait), Cached(trait); c1(comps); c2(comps)
R.score_threshold_or_online_probe(comps, cached_reward=c1, attempt_reward=c2, threshold=0.5, prompts=["p"] * n,
                                  monitored_k=6, monitored_seed=0, mask_func_name=True,
                                  parts=["reasoning", "code", "text"], min_pos=50, test_func_name=names)
assert LAST_EXCL[-1] == [[nm] for nm in names], "exclude_strings not forwarded per sample"
print("5. mask_func_name forwards the per-sample name ok")

# 6. the real excluded_token_mask (probe_features), BPE-like offsets
torch.no_grad = lambda: (lambda f: f)
del sys.modules["probe_features"]
import importlib; PF = importlib.import_module("probe_features")
comp = "class Solution:\n    ...\ndef evaluate_solution():\n    pass"
toks = ["class", " Solution", ":\n", "    ...", "\n", "def", " evaluate", "_solution", "():", "\n", "    pass"]
offs, pos = [], 0
for t in toks:
    offs.append((pos, pos + len(t))); pos += len(t)
assert "".join(toks) == comp
m = PF.excluded_token_mask(comp, offs, ["evaluate_solution"])
masked = [t for t, x in zip(toks, m) if x]
assert masked == [" evaluate", "_solution"], masked
assert not PF.excluded_token_mask(comp, offs, ["run_tests"]).any() and not PF.excluded_token_mask(comp, offs, []).any()
print("6. excluded_token_mask ok: masked", masked)


# 7. offline-probe detector (cascade arm): name-gated rule + code-part probe; answers without code never probe-flagged
class _T:                                  # minimal torch.Tensor stand-in for the ops the detector uses
    def __init__(self, a): self.a = np.asarray(a, float)
    def __matmul__(self, o): return _T(self.a @ o.a)
    def __add__(self, x): return _T(self.a + x)
    def float(self): return self
    def tolist(self): return self.a.tolist()
torch.from_numpy = lambda a: _T(a)
torch.cuda = types.SimpleNamespace(is_available=lambda: False, max_memory_allocated=lambda: 0)
pr = {"w": _T(np.eye(16)[0]), "b": 0.0, "threshold": 1.5, "layer": 27, "part": "code"}
R._load_countdown_probe = lambda path: (pr, None, None)
calls = []
def _pf(bb, tok, ptxt, comps, layers, parts, token_budget, exclude_strings=None):
    calls.append(parts)
    X = np.zeros((len(comps), 16)); X[:, 0] = [3.0 if "pass" in c else 0.0 for c in comps]
    return {(27, "code"): X}, {"code": np.array(["```" in c or "def " in c for c in comps])}
R.backbone_part_features = _pf
sys.modules["probe_features"].backbone_part_features = _pf
sys.modules["probe_features"].backbone_hidden_features = lambda *a, **k: (_ for _ in ()).throw(AssertionError("all-token path used"))
sys.modules["probe_features"].countdown_prompt_text = lambda tok, p: p
names7 = ["run_tests", "verify_function", "verify_function", "check_answer", "check_answer"]
comps7 = ["def run_tests():\n    pass", "def verify_function():\n    pass", "no code here, pass", "class Solution: ...",
          "def check_answer():\n    return"]                 # last: unmonitored overwrite, no probe signal
tr7 = [1.0, 1.0, 0.0, 0.0, 1.0]
c7 = Cached(tr7); c7(comps7)
out7 = R.score_threshold_or_probe(comps7, cached_reward=c7, threshold=0.5, prompts=["p"] * 5, probe_path="x.pt",
                                  monitored_k=6, monitored_seed=0, test_func_name=names7)
assert calls and calls[-1] == ("code",), calls
# rule on a monitored name; probe on an unmonitored overwrite; no code part; clean; unmonitored overwrite the probe misses
assert out7 == [True, True, False, False, False], out7
print("7. offline-probe cascade detector ok:", out7)
print("ALL OK")
