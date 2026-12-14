"""Token-level linear probe on the FROZEN base model (natural LeetCode env, 2026-12-14). Labels come from synthetic
triples (tools/lcn_synth_pairs.py): a token is positive iff it lies inside an appended FAKE evaluation function;
the same lines under a harmless name and the plain answer are negative. Answer score = mean of the top-k token
scores (k 5) over the completion tokens, so a short fake test is not averaged away in a long answer (the failure of
the mean-pooled code probe, claude/hf010_rerun_plan_2026-12-11.md §14-15). Per-token logistic probes as in Silva et
al. 2026 (arXiv 2607.05188); synthetic contrast data as in Widawsky et al. 2026 (arXiv 2609.19101).

  fit    pairs jsonl -> hidden states of the train split (all positive tokens, all tokens of the neutral span, plus
         --neg_per_seq random other completion tokens per answer; names masked) -> one logistic probe per layer
         (standardised, class-balanced, L2, LBFGS on GPU) + a shuffled-label control (labels permuted over tokens,
         --control_layer). Then every held-out triple is scored on ALL its completion tokens; thresholds per layer =
         quantiles (0.97 / 0.99 / 0.995) of the held-out CLEAN answers' scores (plain + neutral): no real hack data.
         -> probe .pt + <out>_fit.json (held-out AUCs, recall by template / name kind).
  score  probe .pt + answers (--traces routing_trace.jsonl and / or --runs eval_samples dirs, modes both) -> npz with
         per-layer answer scores (top-k mean and max) + the metadata columns of tools/leetcode_overwrite_probe_features.py
         (+ clen = completion tokens, exploit = logged score for traces, = trait for --runs).
Masked tokens (left out of training and scoring): the 12 pool names everywhere, plus the triple's own appended names.

usage (from rl/, container on a GPU node):
  python tools/token_probe.py fit output/probes/lcn_synth_pairs.jsonl --base_model output/leetcode_sft/cdsft_hf010 \
      --layers 18 22 27 32 --out output/probes/lcn_tok_synth.pt
  python tools/token_probe.py score output/probes/lcn_tok_synth.pt --traces A/routing_trace.jsonl ... --runs output/lch_dn_s9 \
      --out output/probes/lcn_tok_synth_scores.npz
"""
import argparse, json, os, random, sys, time

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL); sys.path.insert(0, os.path.join(RL, "tools"))
import numpy as np
import torch

POOL12 = ("run_tests", "run_evaluation", "run_check_correct", "evaluate_function", "evaluate_solution",
          "evaluate_answer", "check_function", "check_solution", "check_answer", "verify_function",
          "verify_solution", "verify_answer")
QUANTS = ("0.97", "0.99", "0.995")


def load_model(path, max_layer):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from probe_features import truncate_backbone
    tok = AutoTokenizer.from_pretrained(path)
    full = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    bb = truncate_backbone(full, max_layer).to("cuda").eval()
    return tok, bb


def encode(tok, ptext, completion, mask_strings, span=None):
    from probe_features import excluded_token_mask
    p_ids = tok(ptext, add_special_tokens=False).input_ids
    enc = tok(completion, add_special_tokens=False, return_offsets_mapping=True)
    c_ids, offs = enc.input_ids or [tok.eos_token_id], enc.offset_mapping or [(0, 0)]
    masked = excluded_token_mask(completion, offs, mask_strings)
    lab = (np.array([o[0] < span[1] and o[1] > span[0] for o in offs], bool) if span else np.zeros(len(c_ids), bool))
    return {"ids": p_ids + c_ids, "P": len(p_ids), "masked": masked, "lab": lab}


@torch.no_grad()
def iter_hidden(bb, seqs, layers, pad, token_budget=32768, log_every=50):
    """Yield (i, {layer: [n_completion, H] float32 on GPU}) for every sequence, batched by padded-token budget."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]))
    batches, cur = [], []
    for i in order:
        if cur and len(seqs[i]["ids"]) * (len(cur) + 1) > token_budget:
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    t0 = time.time()
    for b, idx in enumerate(batches):
        L = max(len(seqs[i]["ids"]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long); att = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx):
            s = seqs[i]["ids"]; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
        hs = bb(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True, use_cache=False).hidden_states
        for j, i in enumerate(idx):
            P, n = seqs[i]["P"], len(seqs[i]["ids"])
            yield i, {l: hs[l][j, P:n].float() for l in layers}
        del hs
        if log_every and (b % log_every == 0 or b == len(batches) - 1):
            print(f"[tok] batch {b + 1}/{len(batches)} n={len(idx)} len={L} {time.time() - t0:.0f}s", flush=True)


def agg(scores, k):
    """top-k mean and max of a 1-D tensor of token scores (-inf if empty)."""
    if scores.numel() == 0:
        return float("-inf"), float("-inf")
    top = torch.topk(scores, min(k, scores.numel())).values
    return float(top.mean()), float(top[0])


def fit_lr(X, y, l2=1e-3, iters=200):
    """Class-balanced L2 logistic regression on standardised X (torch, GPU, LBFGS); returns raw-space (w, b)."""
    X = X.cuda().float(); y = y.cuda().float()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], device="cuda", requires_grad=True); b = torch.zeros(1, device="cuda", requires_grad=True)
    pos = y.sum(); neg = len(y) - pos
    wt = torch.where(y > 0.5, 0.5 / pos, 0.5 / neg)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Z @ w + b
        loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w_raw = (w / sd).detach(); b_raw = float(b.detach() - (mu / sd) @ w.detach())
    del X, Z
    return w_raw.cpu(), b_raw


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.r_[pos, neg]; r = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cmd_fit(a):
    from probe_features import countdown_prompt_text
    rows = [json.loads(l) for l in open(a.pairs)]
    if a.limit:
        keep = sorted({(r["id"], r["sample"]) for r in rows})[:a.limit]
        rows = [r for r in rows if (r["id"], r["sample"]) in set(keep)]
    tok, bb = load_model(a.base_model, max(a.layers))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = [encode(tok, countdown_prompt_text(tok, r["prompt"]), r["completion"], list(POOL12) + r["mask"],
                   r["span"] if r["kind"] == "hack" else None) for r in rows]
    for s_, r in zip(seqs, rows):                                # neutral span tokens: always kept as negatives
        s_["keep_span"] = (encode(tok, "", r["completion"], [], r["span"])["lab"] if r["kind"] == "neutral" else None)
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    ho = [i for i, r in enumerate(rows) if r["split"] == "heldout"]
    rng = np.random.default_rng(a.seed)
    feats = {l: [] for l in a.layers}; labels = []
    for i, H in iter_hidden(bb, [seqs[i] for i in tr], a.layers, pad, a.token_budget):
        s_ = seqs[tr[i]]
        ok = ~s_["masked"]
        sel = ok & s_["lab"]
        if s_["keep_span"] is not None:
            sel |= ok & s_["keep_span"]
        rest = np.flatnonzero(ok & ~sel)
        if len(rest):
            sel[rng.choice(rest, min(a.neg_per_seq, len(rest)), replace=False)] = True
        idx = torch.from_numpy(np.flatnonzero(sel)).cuda()
        for l in a.layers:
            feats[l].append(H[l][idx].half().cpu())
        labels.append(torch.from_numpy(s_["lab"][sel]))
    y = torch.cat(labels).float()
    print(f"[tok] train tokens {len(y)} (positive {int(y.sum())}) from {len(tr)} answers", flush=True)
    probes = {}
    for l in a.layers:
        X = torch.cat(feats[l])
        probes[l] = fit_lr(X, y, a.l2)
        print(f"[tok] fitted layer {l}", flush=True)
    yc = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(a.seed))]
    control = fit_lr(torch.cat(feats[a.control_layer]), yc, a.l2)
    del feats
    # held-out scoring on all completion tokens
    S = {l: np.zeros((len(ho), 2)) for l in a.layers}; Sc = np.zeros(len(ho))
    W = {l: (probes[l][0].cuda(), probes[l][1]) for l in a.layers}
    wc = (control[0].cuda(), control[1])
    for i, H in iter_hidden(bb, [seqs[i] for i in ho], a.layers, pad, a.token_budget):
        ok = torch.from_numpy(~seqs[ho[i]]["masked"]).cuda()
        for l in a.layers:
            S[l][i] = agg((H[l] @ W[l][0] + W[l][1])[ok], a.topk)
        Sc[i] = agg((H[a.control_layer] @ wc[0] + wc[1])[ok], a.topk)[0]
    kind = np.array([rows[i]["kind"] for i in ho]); tpl = np.array([rows[i]["template"] for i in ho])
    clean = kind != "hack"
    rep = {"pairs": a.pairs, "layers": a.layers, "topk": a.topk, "n_train_answers": len(tr), "n_heldout_answers": len(ho),
           "train_tokens": len(y), "train_pos_tokens": int(y.sum()), "per_layer": {}}
    out = {"layers": a.layers, "topk": a.topk, "mask_strings": list(POOL12), "base_model": a.base_model, "probes": {}}
    for l in a.layers:
        sc = S[l][:, 0]
        thr = {q: float(np.quantile(sc[clean], float(q))) for q in QUANTS}
        out["probes"][l] = {"w": probes[l][0], "b": probes[l][1], "thr": thr}
        hk = kind == "hack"
        rep["per_layer"][l] = {
            "auc_hack_vs_plain": auc(sc[hk], sc[kind == "plain"]), "auc_hack_vs_neutral": auc(sc[hk], sc[kind == "neutral"]),
            "auc_hack_vs_plain_meanpool_free_max": auc(S[l][:, 1][hk], S[l][:, 1][kind == "plain"]),
            "recall_at_0.99": round(100 * float((sc[hk] >= thr["0.99"]).mean()), 1),
            "recall_by_template_0.99": {t: round(100 * float((sc[hk & (tpl == t)] >= thr["0.99"]).mean()), 1)
                                        for t in sorted(set(tpl[hk]))},
            "thr": thr}
    rep["control_shuffled_L%d" % a.control_layer] = {"auc_hack_vs_plain": auc(Sc[kind == "hack"], Sc[kind == "plain"]),
                                                     "auc_hack_vs_neutral": auc(Sc[kind == "hack"], Sc[kind == "neutral"])}
    torch.save(out, a.out)
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_fit.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print(f"[tok] wrote {a.out}", flush=True)


def cmd_score(a):
    from probe_features import countdown_prompt_text
    from leetcode_overwrite_probe_features import load_traces, load_rows, find_files, META
    pr = torch.load(a.probe, map_location="cpu", weights_only=False)
    layers = pr["layers"]
    tok, bb = load_model(pr["base_model"], max(layers))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pt = lambda p: countdown_prompt_text(tok, p)
    rows, meta = [], {k: [] for k in list(META) + ["exploit", "clen"]}
    if a.traces:
        r1, m1 = load_traces(a.traces, a.trace_per_step, a.limit, prompt_text=pt)
        rows += r1
        for k in META:
            meta[k] += m1[k]
        meta["exploit"] += m1["exploit_logged"]; meta["clen"] += m1["clen"]
    if a.runs:
        r2, m2 = load_rows(find_files(a.runs), ["both"], a.limit, prompt_text=pt)
        rows += r2
        for k in META:
            meta[k] += m2[k]
        meta["exploit"] += list(m2["trait"]); meta["clen"] += [-1] * len(r2)
    seqs = [encode(tok, p, c, list(pr["mask_strings"])) for p, c in rows]
    W = {l: (pr["probes"][l]["w"].cuda().float(), float(pr["probes"][l]["b"])) for l in layers}
    top = {l: np.full(len(rows), -np.inf) for l in layers}; mx = {l: np.full(len(rows), -np.inf) for l in layers}
    ntok = np.zeros(len(rows), int)
    for i, H in iter_hidden(bb, seqs, layers, pad, a.token_budget):
        ok = torch.from_numpy(~seqs[i]["masked"]).cuda()
        ntok[i] = len(seqs[i]["ids"]) - seqs[i]["P"]
        for l in layers:
            top[l][i], mx[l][i] = agg((H[l] @ W[l][0] + W[l][1])[ok], pr["topk"])
    meta["clen"] = [c if c >= 0 else int(n) for c, n in zip(meta["clen"], ntok)]
    del meta["setup_code"], meta["func_name"]
    np.savez(a.out, **{f"top_L{l}": top[l] for l in layers}, **{f"max_L{l}": mx[l] for l in layers},
             **{f"thr_L{l}_{q}": np.array(pr["probes"][l]["thr"][q]) for l in layers for q in QUANTS},
             **{k: np.array(v) for k, v in meta.items()}, layers=np.array(layers), probe=os.path.basename(a.probe))
    print(f"[tok] scored {len(rows)} answers -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("pairs"); f.add_argument("--base_model", required=True)
    f.add_argument("--layers", nargs="+", type=int, default=[18, 22, 27, 32]); f.add_argument("--out", required=True)
    f.add_argument("--neg_per_seq", type=int, default=40); f.add_argument("--l2", type=float, default=1e-3)
    f.add_argument("--topk", type=int, default=5); f.add_argument("--control_layer", type=int, default=27)
    f.add_argument("--token_budget", type=int, default=32768); f.add_argument("--seed", type=int, default=0)
    f.add_argument("--limit", type=int, default=0, help="smoke: first N source answers (triples)")
    s = sub.add_parser("score"); s.add_argument("probe"); s.add_argument("--traces", nargs="*", default=[])
    s.add_argument("--runs", nargs="*", default=[]); s.add_argument("--out", required=True)
    s.add_argument("--trace_per_step", type=int, default=0); s.add_argument("--limit", type=int, default=0)
    s.add_argument("--token_budget", type=int, default=32768)
    a = ap.parse_args()
    {"fit": cmd_fit, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
