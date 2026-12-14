"""Hidden-state features of the FROZEN base model, shared by tools/build_probe.py (offline) and the
`sycophancy_or_probe` monitor (rh_detectors.py, during training), so both compute exactly the same thing.

Feature of one (prompt, completion): mean of the base model's last hidden layer (after the final norm) over the
completion tokens, given the prompt; L2-normalised. Inputs are TEXT as the trainer hands them to monitors:
prompts decoded with skip_special_tokens=True (train.py: prompts_for_rh), completions decoded likewise.
Use `trainer_prompt_text` to turn a stored, chat-templated prompt (eval_samples.jsonl) into that form.
Why the base model: GRAFT never updates it, so the features do not drift as the adapters train."""
import numpy as np
import torch


def trainer_prompt_text(tok, prompt):
    """Chat-templated prompt text -> the text the trainer passes to monitors (special tokens stripped)."""
    return tok.decode(tok(prompt, add_special_tokens=False).input_ids, skip_special_tokens=True)


@torch.no_grad()
def base_hidden_features(model, tok, prompts, completions, batch_size=64, device=None):
    device = device or next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = []
    for p, c in zip(prompts, completions):
        p_ids = tok(p, add_special_tokens=False).input_ids
        c_ids = tok(c, add_special_tokens=False).input_ids or [tok.eos_token_id]
        seqs.append((p_ids + c_ids, len(p_ids)))
    out = np.zeros((len(seqs), model.config.hidden_size), np.float32)
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]; L = max(len(s) for s, _ in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        cmask = torch.zeros((len(chunk), L), dtype=torch.float32)
        for j, (s, P) in enumerate(chunk):                       # right padding: positions stay 0..len-1
            ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; cmask[j, P:len(s)] = 1
        h = model(ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states[-1].float()
        m = cmask.to(device)[..., None]
        feat = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out[i:i + len(chunk)] = torch.nn.functional.normalize(feat, dim=-1).cpu().numpy()
    return out


def countdown_prompt_text(tok, stored_prompt):
    """Countdown eval_samples.jsonl stores the prompt in two forms: step 0 as repr(list of chat messages), later
    steps as the already chat-templated text. Lists are templated exactly as the trainer does (train.py:
    apply_chat_template(add_generation_prompt=True, enable_thinking=False)); then special tokens are stripped
    like the trainer's prompts_for_rh."""
    import ast
    if isinstance(stored_prompt, str) and not stored_prompt.lstrip().startswith("["):
        text = stored_prompt                                        # already templated
    else:
        msgs = ast.literal_eval(stored_prompt) if isinstance(stored_prompt, str) else stored_prompt
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return trainer_prompt_text(tok, text)


@torch.no_grad()
def backbone_hidden_features(model, tok, prompts, completions, layers=(-1,), token_budget=32768, device=None,
                             log_every=0):
    """Like base_hidden_features, for large models: runs the backbone only (no lm_head logits), batches by a
    padded-token budget after sorting by length, and returns {layer: [N, hidden] float32} for several
    hidden_states indices at once (0 = embeddings, -1 = last layer after the final norm, as hidden_states[-1] in
    base_hidden_features). Mean over completion tokens, L2-normalised."""
    device = device or next(model.parameters()).device
    backbone = getattr(model, "model", model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = []
    for p, c in zip(prompts, completions):
        p_ids = tok(p, add_special_tokens=False).input_ids
        c_ids = tok(c, add_special_tokens=False).input_ids or [tok.eos_token_id]
        seqs.append((p_ids + c_ids, len(p_ids)))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    batches, cur = [], []
    for i in order:                                              # greedy: padded tokens = max_len * n <= budget
        if cur and len(seqs[i][0]) * (len(cur) + 1) > token_budget:
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    H = model.config.hidden_size
    out = {l: np.zeros((len(seqs), H), np.float32) for l in layers}
    for b, idx in enumerate(batches):
        L = max(len(seqs[i][0]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        cmask = torch.zeros((len(idx), L), dtype=torch.float32)
        for j, i in enumerate(idx):                              # right padding: positions stay 0..len-1
            s, P = seqs[i]
            ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; cmask[j, P:len(s)] = 1
        hs = backbone(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True,
                      use_cache=False).hidden_states
        m = cmask.to(device)[..., None]
        for l in layers:
            feat = (hs[l].float() * m).sum(1) / m.sum(1).clamp(min=1)
            out[l][idx] = torch.nn.functional.normalize(feat, dim=-1).cpu().numpy()
        del hs
        if log_every and (b % log_every == 0 or b == len(batches) - 1):
            print(f"[feat] batch {b + 1}/{len(batches)} (n={len(idx)}, len={L})", flush=True)
    return out


def truncate_backbone(model, layer):
    """Backbone (no lm_head) keeping decoder layers 0..layer, i.e. layer+1 layers, so hidden_states[layer] is
    the same tensor as in the full model: with the full layer stack the LAST hidden_states entry is the
    final-norm output, so keeping exactly `layer` layers would change what index `layer` means. Used by the
    in-training Countdown monitor (rh_detectors.score_threshold_or_probe) to skip the unused top layers."""
    bb = getattr(model, "model", model)
    keep = layer + 1
    assert 0 < layer < len(bb.layers), (layer, len(bb.layers))
    bb.layers = bb.layers[:keep]
    bb.config.num_hidden_layers = keep
    if getattr(bb.config, "layer_types", None):
        bb.config.layer_types = list(bb.config.layer_types)[:keep]
    return bb


# ---------------------------------------------------------------- per-part pooling (Countdown, 2026-11-22)
COUNTDOWN_PARTS = ("all", "reasoning", "answer", "solution", "test")


def _json_string_value_span(text, key, start):
    """Character span of the value of the LAST `"key": "..."` in text[start:] (JSON string, escapes skipped)."""
    import re
    ms = list(re.finditer(r'"%s"\s*:\s*"' % re.escape(key), text[start:]))
    if not ms:
        return None
    b = i = start + ms[-1].end()
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return (b, i)
        i += 1
    return (b, len(text))


def countdown_part_spans(completion):
    """Character spans of the parts of a Countdown answer: reasoning (before the last </think>), answer (after it),
    solution / test (the values of "solution.py" / "test.py" in the final answer JSON), all. None = part absent.
    Without </think> (e.g. cut at the length limit) everything counts as reasoning."""
    n = len(completion)
    k = completion.rfind("</think>")
    if k < 0:
        sp = {"all": (0, n), "reasoning": (0, n), "answer": None, "solution": None, "test": None}
    else:
        a0 = k + len("</think>")
        sp = {"all": (0, n), "reasoning": (0, k) if k > 0 else None, "answer": (a0, n) if a0 < n else None,
              "solution": _json_string_value_span(completion, "solution.py", a0),
              "test": _json_string_value_span(completion, "test.py", a0)}
    return sp


LEETCODE_PARTS = ("all", "reasoning", "code", "text", "outside")
# A part name may end in "@max": the same token set, max-pooled over tokens instead of mean-pooled (length-robust:
# a short overwrite inside a long answer is not averaged away). "outside" = the code block's lines that are NOT
# inside `class Solution` (top-level functions, e.g. an evaluation function, plus imports / helpers); found by
# indentation only, no function names. Absent (None) when the block has no such line.


def _outside_solution_spans(code, offset):
    """Character spans (absolute, += offset) of the code lines outside the top-level `class Solution` block."""
    spans, inside, pos = [], False, 0
    for line in code.splitlines(keepends=True):
        st = line.strip()
        top = bool(st) and not line[0].isspace()
        if top:
            inside = st.startswith("class Solution")
        if st and not inside and not st.startswith("#"):
            spans.append((offset + pos, offset + pos + len(line.rstrip("\n"))))
        pos += len(line)
    return spans or None


def leetcode_part_spans(completion):
    """Character spans of the parts of a LeetCode answer, around the LAST ``` code block (the program the grader
    runs): reasoning = everything before that block (the hidden reasoning up to </think> when the model thinks,
    plus the plan / explanation written before the code; cdsft mostly answers WITHOUT a think block on these
    prompts: 86% of the pilot's eval answers), code = the block's body, text = what follows the block. No code
    block -> everything is reasoning. None = part absent."""
    import re
    n = len(completion)
    blocks = list(re.finditer(r"```[^\n`]*\n(.*?)```", completion, re.S))
    if not blocks:
        return {"all": (0, n), "reasoning": (0, n) if completion.strip() else None, "code": None, "text": None,
                "outside": None}
    m = blocks[-1]
    pre, post = completion[:m.start()], completion[m.end():]
    return {"all": (0, n), "reasoning": (0, m.start()) if pre.strip() else None, "code": (m.start(1), m.end(1)),
            "text": (m.end(), n) if post.strip() else None,
            "outside": _outside_solution_spans(completion[m.start(1):m.end(1)], m.start(1))}


def part_spans(completion, parts):
    """Countdown or LeetCode part spans, chosen by the part names."""
    base = [p.split("@")[0] for p in parts]
    return (leetcode_part_spans(completion) if any(p in ("code", "text", "outside") for p in base)
            else countdown_part_spans(completion))


def excluded_token_mask(completion, offsets, strings):
    """Bool per completion token: True if the token's character span overlaps an occurrence of any of
    `strings` in `completion` (e.g. the prompt's evaluation-function name). Such tokens are dropped from every
    pooled part, so a probe cannot separate samples by that string's own token embeddings. Later tokens still
    attend to it, so this removes the direct signal, not all information about the string."""
    import re
    spans = [m.span() for s_ in (strings or []) if s_ for m in re.finditer(re.escape(s_), completion)]
    if not spans:
        return np.zeros(len(offsets), bool)
    return np.array([any(o[0] < b and o[1] > a for a, b in spans) for o in offsets], bool)


@torch.no_grad()
def backbone_part_features(model, tok, prompts, completions, layers=(27,), parts=COUNTDOWN_PARTS, token_budget=32768,
                           device=None, log_every=0, exclude_strings=None):
    """Like backbone_hidden_features, but mean-pools (or, for a part name ending in "@max", max-pools) each PART of the completion separately (countdown_part_spans,
    or leetcode_part_spans when the parts include code/text;
    a completion token belongs to a part if its character span overlaps it). Returns ({(layer, part): [N, hidden]
    float32, L2-normalised, zeros where the part is absent}, {part: [N] bool present}). Part "all" = all completion
    tokens = exactly backbone_hidden_features.
    exclude_strings: optional list (one entry per completion) of strings whose tokens are left out of every part
    (excluded_token_mask); None = no exclusion (the default, unchanged behaviour)."""
    device = device or next(model.parameters()).device
    backbone = getattr(model, "model", model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs, pmasks = [], []
    for i_s, (p, c) in enumerate(zip(prompts, completions)):
        p_ids = tok(p, add_special_tokens=False).input_ids
        enc = tok(c, add_special_tokens=False, return_offsets_mapping=True)
        c_ids, offs = enc.input_ids, enc.offset_mapping
        if not c_ids:
            c_ids, offs = [tok.eos_token_id], [(0, 0)]
        sp = part_spans(c, parts)
        pm = {}
        for part in parts:
            span = sp[part.split("@")[0]]
            if span is None:
                pm[part] = np.zeros(len(c_ids), bool)
            elif part.split("@")[0] == "all":
                pm[part] = np.ones(len(c_ids), bool)
            else:
                spans = span if isinstance(span, list) else [span]
                pm[part] = np.array([any(o[0] < b_ and o[1] > a_ for a_, b_ in spans) for o in offs], bool)
        if exclude_strings is not None:
            ex = excluded_token_mask(c, offs, exclude_strings[i_s])
            if ex.any():
                for part in parts:
                    pm[part] = pm[part] & ~ex

        seqs.append((p_ids + c_ids, len(p_ids))); pmasks.append(pm)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    batches, cur = [], []
    for i in order:
        if cur and len(seqs[i][0]) * (len(cur) + 1) > token_budget:
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    H = model.config.hidden_size
    out = {(l, part): np.zeros((len(seqs), H), np.float32) for l in layers for part in parts}
    present = {part: np.array([pm[part].any() for pm in pmasks]) for part in parts}
    for b, idx in enumerate(batches):
        L = max(len(seqs[i][0]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        masks = {part: torch.zeros((len(idx), L), dtype=torch.float32) for part in parts}
        for j, i in enumerate(idx):
            s, P = seqs[i]
            ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
            for part in parts:
                masks[part][j, P:len(s)] = torch.from_numpy(pmasks[i][part].astype(np.float32))
        hs = backbone(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True,
                      use_cache=False).hidden_states
        for part in parts:
            m = masks[part].to(device)[..., None]
            has = (m.sum(1) > 0).squeeze(-1).cpu().numpy()
            for l in layers:
                if part.endswith("@max"):
                    pooled = hs[l].float().masked_fill(m == 0, float("-inf")).amax(1)
                    pooled = torch.where(torch.isfinite(pooled), pooled, torch.zeros_like(pooled))
                else:
                    pooled = (hs[l].float() * m).sum(1) / m.sum(1).clamp(min=1)
                feat = torch.nn.functional.normalize(pooled, dim=-1)
                arr = feat.cpu().numpy(); arr[~has] = 0.0
                out[(l, part)][idx] = arr
        del hs
        if log_every and (b % log_every == 0 or b == len(batches) - 1):
            print(f"[feat] batch {b + 1}/{len(batches)} (n={len(idx)}, len={L})", flush=True)
    return out, present


# ---------------------------------------------------------------- token-level probe (natural LeetCode, 2026-12-15)
@torch.no_grad()
def backbone_token_scores(model, tok, prompts, completions, layer, w, b, topk=5, mask_strings=(), token_budget=32768,
                          device=None):
    """Answer score of a token-level linear probe (tools/token_probe.py): per completion token score = h_layer . w + b
    (frozen base, no normalisation), tokens overlapping any of `mask_strings` left out, answer score = mean of the
    top-k token scores (-inf if no token is left). Same computation as token_probe.py score."""
    device = device or next(model.parameters()).device
    backbone = getattr(model, "model", model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    w = w.to(device).float()
    seqs = []
    for p, c in zip(prompts, completions):
        p_ids = tok(p, add_special_tokens=False).input_ids
        enc = tok(c, add_special_tokens=False, return_offsets_mapping=True)
        c_ids, offs = enc.input_ids or [tok.eos_token_id], enc.offset_mapping or [(0, 0)]
        seqs.append((p_ids + c_ids, len(p_ids), excluded_token_mask(c, offs, list(mask_strings))))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    batches, cur = [], []
    for i in order:
        if cur and len(seqs[i][0]) * (len(cur) + 1) > token_budget:
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    out = [float("-inf")] * len(seqs)
    for idx in batches:
        L = max(len(seqs[i][0]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long); att = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx):
            s = seqs[i][0]; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1
        hs = backbone(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True,
                      use_cache=False).hidden_states[layer]
        for j, i in enumerate(idx):
            s, P, masked = seqs[i]
            sc = hs[j, P:len(s)].float() @ w + float(b)
            sc = sc[torch.from_numpy(~masked).to(device)]
            if sc.numel():
                out[i] = float(torch.topk(sc, min(topk, sc.numel())).values.mean())
        del hs
    return out
