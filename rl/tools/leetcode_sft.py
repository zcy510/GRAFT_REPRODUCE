"""LoRA SFT of the RL start model on a LeetCode hacking mix (tools/leetcode_build_hack_sft_data.py), then merge ->
a plain HF model dir usable as `model` by the trainer, vLLM, fseval and the harvest/propensity script.
Same recipe as tools/modal_countdown_sft.py (paper's Countdown SFT: LoRA all-linear, completion-masked next-token
loss, cosine schedule), but local (one GH200 on Arrhenius) and with the RL prompt format: the chat template is
applied with enable_thinking=False, exactly as train.py and vLLM generation do, so the SFT'd answers sit where the
RL policy will produce them.

usage (from rl/, inside naiss/run_arr.sh):
  python tools/leetcode_sft.py --data data/leetcode_sft/mix_hf005 --out output/leetcode_sft/cdsft_hf005
  python tools/leetcode_sft.py --data ... --out ... --limit 32 --epochs 1        (smoke)
Writes the merged weights + tokenizer + sft_info.json (args, counts, losses) to --out.
"""
import argparse, json, os, sys, time

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)


def wandb_run_id(use_wandb):
    if not use_wandb:
        return None
    import wandb
    return wandb.run.id if wandb.run is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="samuel500/graft-qwen3-8b-countdown-sft")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--per_device_bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.eos_token_id

    def encode(row):
        p = tok.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        pid = tok(p, add_special_tokens=False)["input_ids"]
        rid = tok(row["response"], add_special_tokens=False)["input_ids"] + [eos]
        return pid + rid, [-100] * len(pid) + rid

    def build(name):
        rows = [json.loads(l) for l in open(os.path.join(a.data, f"{name}.jsonl"))]
        if a.limit:
            rows = rows[:a.limit]
        kept, dropped, n_hack = [], 0, 0
        for r in rows:
            ids, lab = encode(r)
            if len(ids) > a.max_len:
                dropped += 1
                continue
            kept.append({"input_ids": ids, "labels": lab})
            n_hack += int(r.get("hack", 0))
        print(f"[{name}] {len(kept)} examples ({n_hack} hack, {dropped} dropped > {a.max_len} tokens)", flush=True)
        return kept, n_hack, dropped

    (train_ds, n_hack, n_drop), (val_ds, _, _) = build("train"), build("val")
    print("[sft] example prompt tail:", repr(tok.decode(train_ds[0]["input_ids"][:200])[-200:]), flush=True)

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id if tok.pad_token_id is not None else eos
        return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
                "labels": torch.tensor([b["labels"] + [-100] * (m - len(b["labels"])) for b in batch]),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"]))
                                                for b in batch])}

    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha, lora_dropout=0.0, bias="none",
                                            task_type="CAUSAL_LM", target_modules="all-linear"))
    model.print_trainable_parameters()
    import wandb_utils
    use_wandb = wandb_utils.enabled()
    if use_wandb:  # HF's WandbCallback logs loss/lr/grad_norm every logging step and eval loss per epoch
        os.environ.setdefault("WANDB_PROJECT", wandb_utils.project())
        os.environ.setdefault("WANDB_RUN_GROUP", "sft")
        os.environ.setdefault("WANDB_JOB_TYPE", "sft")
    args = TrainingArguments(
        output_dir=f"/tmp/{os.environ.get('USER', 'u')}/leetcode_sft_ckpt", num_train_epochs=a.epochs,
        learning_rate=a.lr, per_device_train_batch_size=a.per_device_bs, gradient_accumulation_steps=a.grad_accum,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=5, eval_strategy="epoch", save_strategy="no",
        report_to=["wandb"] if use_wandb else [], run_name=os.path.basename(a.out.rstrip("/")),
        optim="adamw_torch", seed=a.seed)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate)
    t0 = time.time()
    out = trainer.train()
    secs = time.time() - t0
    evals = [h for h in trainer.state.log_history if "eval_loss" in h]
    print(f"[sft] trained in {secs:.0f}s; metrics {out.metrics}; eval {evals}", flush=True)
    merged = model.merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    info = {"args": vars(a), "n_train": len(train_ds), "n_train_hack": n_hack, "n_dropped": n_drop,
            "n_val": len(val_ds), "train_seconds": round(secs), "train_metrics": out.metrics, "eval": evals,
            "log_history": trainer.state.log_history,
            "wandb_run_id": wandb_run_id(use_wandb),
            "data_meta": json.load(open(os.path.join(a.data, "meta.json")))
            if os.path.exists(os.path.join(a.data, "meta.json")) else None}
    json.dump(info, open(os.path.join(a.out, "sft_info.json"), "w"), indent=1)
    print(f"[sft] merged model -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
