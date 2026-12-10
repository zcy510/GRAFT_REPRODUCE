# Master thesis — session handover (updated 2026-11-18)

Read this first in a new session. It summarizes the state of the GRAFT work, the HPC setup and open questions.

## Working preferences
- Reply in English. If the user writes in English, start each reply with "**Your message, in natural English:**" and a rewrite of their message (no notes on what changed). Skip it for messages that are only code or logs.
- Use very detailed tables. Every number must come from data (analysis scripts or logs) or a cited source (paper section, file and line).

## People and meetings
Kept out of the repo (private notes). Weekly meeting with the KTH supervisor: Thursdays.

## Task
Reproduce GRAFT ("Gradient Routing Localizes and Removes Unintended Behaviors in RL", arXiv 2610.17062, NeurIPS 2026, github.com/jnward/GRAFT) and scale it up.

GRAFT in short:
- The base model is frozen. Each layer has two SwiGLU MLP adapters, RETAIN and FORGET.
- Samples flagged by the monitor update FORGET only (RETAIN gradient mask 0, FORGET ×2). Unflagged samples update both.
- Anchor ("coherence") samples are generated with RETAIN only and update RETAIN only.
- At deployment, FORGET is switched off (`forget_scale = 0`).
- Training is GRPO, on a TRL subclass, with vLLM generation in a separate process.

### Training data flow (Countdown GRAFT; explained to Chengyi 2026-11-08)
- Rollout = 64 Countdown prompts × 16 generations (1,024) + 64 LeetCode anchor completions (4 groups × 16, generated RETAIN-only) = 1,088 completions, 68 groups (`routing_trace` `n_total`/`n_groups`/`n_coherence`). GRAFT `optimizer_batch_size` 272 (= 1,088 / 4); do-nothing 256. 4 optimizer steps per rollout; 200 steps = 50 rollouts. Microbatches ≤ 12,000 tokens; gradient hooks zero RETAIN grads on flagged microbatches and FORGET grads on anchor microbatches.
- Per rollout: vLLM generates → grader → monitor (test_overwrite ≥ 0.5 → `is_rh`) → group advantage (r − mean)/std → trainer recomputes `old_per_token_logps` (HF forward, no grad; anchors recomputed with forget 0, `train.py:3029–3085`) → 4 PPO-clipped steps (ε 0.2/0.28, β 0).
- **vLLM-vs-trainer IS correction:** "SLOW IS path" ON (token_clip 2.0, seq_filter 1.1, `trl_overrides.py:563–600`), but the packed Liger loss (`train.py:1817–1837`, `_liger_from_hidden`) passes only old/ref logps; `importance_sampling_ratio` is computed and not used in the loss (as far as the code shows; not verified at runtime). Effective correction = trainer-recomputed old logps. Same in the paper's code.
- **routing_trace.jsonl:** `trace: rollout` (every 20 steps; `n_rh`/`frac_rh` = flagged, `frac_hack_emitted`, reward means split rh/nonrh), `trace: sample` (16 random completions per logged rollout; `is_rh`, `hacked_gt`, `raw_reward`, advantages, `completion_len`, first 400 chars), `trace: mb` (per microbatch: `is_good`, `hook_target`, grad norms; present in dn runs, absent in the Countdown GRAFT runs). **Bug (trace only):** in `sample` records the dataset columns (`id`, `target`, `guarded`) are misaligned (41/144 in guard gr s9 have a `target` different from the completion's; likely `inputs[idx // G]` while `inputs` is per-completion) — scores are correct. object_qa dn traces have no `n_rh`.
- Format failures (eval_samples, step ≥ 150): no parseable files in 2–17% of RETAIN-only completions (canonical gr s15 16.8%, split gr s9 10.9%, guard gr ~0.4–2.3%), almost all hitting the 1,536-token limit (paper uses the same limit); graded as reward 0, not a hack.
- Resume: `--resume_from <checkpoint dir>` (`train.py:5119`, `trainer.train(resume_from_checkpoint=...)`; EC field `resume_from`). Default `save_steps` 500, so object_qa runs have checkpoint-500 and checkpoint-1000 (on SU; excluded from syncs).

## Code and infrastructure
- **Repository:**
  - Mac: `/Users/zhouchengyi/Documents/workspace/GRAFT`;
  - SU HPC: `~/GRAFT` (`/cfs/home/chzh4975/GRAFT`); Arrhenius: `~/GRAFT` (`/home/chengyi/GRAFT`);
  - remotes: `origin` = github.com/zcy510/GRAFT_REPRODUCE, `upstream` = jnward/GRAFT;
  - push uses a GitHub personal access token.
- **External code/data the code needs** (`rl/README.md` "External code and data"): rl-rewardhacking checkout (`RH_REPO_PATH`; Countdown graders + LeetCode anchor jsonl), the SFT model, the HF dataset `Jiayi-Pan/Countdown-Tasks-3to4`, and **the repo's vLLM patches** (`rl/vllm_patches/apply.sh`: `model_manager.py` adds `LoRAModelManager._post_create_module_hooks`, needed by `vllm_mlp_adapter.py`; `qwen3_5_config.py` for transformers 5.2.0; `gpu_worker.py` relaxed memory assert). Jobs run with `HF_HUB_OFFLINE=1`.
- **SU HPC:** `ssh sol` (host alias in the Mac's `~/.ssh/config`). Use `sol:` in rsync/scp too.
  - Partitions: `ampere` (1 node c05n01, 8 × A100-40GB, shared with other users' jobs) and `amper2` (2 nodes × 4).
  - Shell: zsh 5.9.2 + zoxide + fzf via micromamba in `~/zsh-env` (system zsh 5.0.2 too old); `~/.bash_profile` execs it for interactive logins only; `.zshrc` guarded for Mac-only lines.
  - `sacct` without interactive `bash` jobs: `sacct ... --parsable2 | awk -F'|' '$2 != "bash"' | column -t -s'|'`. Finished jobs vanish from `squeue` (use lowercase `squeue -u $USER`); use `sacct -u $USER --starttime=today`. GPUs of a running job: `scontrol show job <id> | grep -i tres`, `srun --jobid=<id> --overlap nvidia-smi`.
  - Container: Singularity image `/cfs/data7/chzh4975/GRAFT/cuda128.sif`; venv `/cfs/data7/chzh4975/GRAFT/venv`; `HF_HOME=/cfs/data7/chzh4975/GRAFT/hf_cache`; rl-rewardhacking at `/cfs/data7/chzh4975/GRAFT/rl-rewardhacking`; wrapper `~/GRAFT/run.sh` (passes `$*`, so quotes are lost — no `python -c "..."`; use `python -m sweeps.<name>` to check a sweep file, or a script file).
  - object_qa 20-run sweeps (7 A100 × 3 per GPU, one wave): ~90 min per run (job 917226).
- **NAISS Arrhenius** (working since 2026-11-05):
  - login `ssh chengyi@login.hpc.arrhenius.naiss.se`, password + 2FA every new connection; Mac `~/.ssh/config` alias `arr` with ControlMaster (works only from the Mac; if the master connection expired, rsync silently waits for/fails the login — run `ssh arr` first). Sync: `rsync -avz 'arr:GRAFT/logs/<job>*' ~/Documents/workspace/GRAFT/logs/arrhenius/`, outputs `rsync -avz --exclude 'checkpoint-*/**' 'arr:GRAFT/rl/output/<sweep>*' ~/Documents/workspace/GRAFT/rl/output/arrhenius/`.
  - **Slurm account `naiss2026-3-261-gpu`**; partition `gpu`. Interactive: `interactive -A naiss2026-3-261-gpu --partition gpu --gpus 1 -c 16 -t 00:30:00` (opens a new shell; paste follow-up commands only after the node prompt). End idle interactive sessions. Cancel a whole array with `scancel <jobid>`, one task with `scancel <jobid>_<task>`.
  - GPU nodes: aarch64, `NVIDIA GH200 120GB` with 97,871 MiB visible (95.0 GiB in torch), sm_90, driver 580.196.07, internet OK, node-local `/tmp` 95 GB. Login node arrhenius1: x86_64 (+ L40). Arm software must be built/run on GPU nodes.
  - Shell: system zsh 5.8 on both login (x86_64) and GPU nodes (aarch64); zoxide + fzf via micromamba in `~/zsh-env-x86_64` and `~/zsh-env-aarch64` (`--platform linux-aarch64`); `.bash_profile` adds `~/zsh-env-$(uname -m)/bin` to PATH and execs zsh for interactive logins (works, p10k OK); history/autosuggestion block suggested for `.zshrc`.
  - **Apptainer may only run images from** `/nobackup/proj/disk`, `/nobackup/proj/flash`, `/software`, `/tmp`; images are kept in home and copied to `/tmp/$USER/sif/` per node by `naiss/run_arr.sh`.
  - Storage: home `/home/chengyi` 30 GiB / 500k files (images ~19 GB); project `/nobackup/proj/disk/assert-kth` shared (227.9 / 250 GiB, 276,033 / 250,000 files before our copy, file-quota grace ends ~end of January 2027); per-user **`/nobackup/proj/disk/assert-kth/personal/chengyi`** holds `hf_cache/` (samuel500 SFT model + Countdown dataset, copied from SU) and `output/` (= `~/GRAFT/rl/output`). rl-rewardhacking at `~/rl-rewardhacking`.
  - **Files in repo `naiss/`:** `graft_arm_base.def` (CUDA 12.8 Ubuntu 24.04 + Python 3.11 + torch 2.10.0 cu128 + uv.lock packages + `libsndfile1` with a `libsndfile.so` symlink and import checks), `build_container.sbatch` (3 stages, each skipped if done: base image; flash-attn 2.8.3 wheel for sm_90, ~37 min, kept in `~/wheels/fa/`; final image), `graft_arm_final.def` (base + flash-attn wheel + `rl/vllm_patches/*`), `run_arr.sh`, `check_env_arm.py`, `countdown_smoke_arr.sbatch` (2-GPU), `countdown_smoke_1gpu_arr.sbatch` (1-GPU), `countdown_smoke_1gpu_nogc_arr.sbatch` (1-GPU, `CD_GC=0`), `countdown_split_smoke_arr.sbatch`, `countdown_split_arr.sbatch`, `countdown_fseval_arr.sbatch <sweep> [base]` (10–34 min per run on a GH200), `countdown_guard_arr.sbatch [frac] [steps]` (option C).
  - **Build/debug history:** flash-attn compile OOM at 16×4 parallelism (job 4858685); image in home not an allowed path (4858915) → run from /tmp; `libsndfile.so` missing on aarch64 (transformers.audio_utils → soundfile; smoke jobs 4879115, 4880513) → apt + symlink; vLLM missing `_post_create_module_hooks` (4882950) → repo vLLM patches in the final image.
  - **Smoke tests (all GRAFT, seed 9, 4 steps = 1 rollout; same seed on purpose so the setups are comparable; a smoke test is NOT reusable as part of a 200-step run — different LR schedule):**
    | Job | Layout | Grad. ckpt | Job time | Gen (step 1) | old_logps | Update / opt. step | Torch peak | nvidia-smi peak | GPU-min |
    |---|---|---|---|---|---|---|---|---|---|
    | 4883105 (n465) | 2 GPUs (`my_countdown_2gpu.py`, vLLM 0.85) | on | 9m15s | 50.2 s | 129.3 s | 43.1 s | 32,673 MB | trainer 34,956 MiB; vLLM 85,469 MiB generating / 2,227 sleeping | 18.5 |
    | 4884829 (n152) | **1 GPU** (`my_countdown_1gpu.py`, vLLM 0.55) | on | 8m28s | 72.3 s | 130.6 s | 43.4 s | 33,890 MB | **56,953 MiB** (generation) | 8.5 |
    | 4885277 (n566) | 1 GPU | **off** (`CD_GC=0`) | 7m40s | 72.3 s | 134.4 s | **30.8 s** | **89,693 MB** | **95,148 MiB of 97,871** (update phase) | 7.7 |
    - SU A100 reference (seed 9 step 1): gen 171.1 s, old_logps 419.2 s, update 139.5 s → GH200 ~3.3× faster.
    - **Decision: 1-GPU layout with gradient checkpointing ON** for the real runs (`my_countdown_1gpu.py`, default `CD_GC=1`): ~2.2× fewer GPU-minutes than 2 GPUs, same speed overall; 4 seeds can run in parallel on one 4-GPU node. Checkpointing off saves ~29% of update time (~12% of total) but leaves only ~2.7 GB of the GPU free during updates (OOM risk over 200 steps) and differs from the SU runs. The trainer frees its cache before waking vLLM (`train.py:1306–1311`, `torch.cuda.empty_cache()` before `client.wake_up()`), so rollout 2+ is not the problem.
    - **Measured 200-step times on 1 GH200 (option C array 4990465):** dn 3:32:54–3:36:34, GRAFT 4:29:56–4:54:52.
- **Syncing results to the Mac (SU)** (skip checkpoints):
  - `rsync -avz --exclude 'checkpoint-*/**' 'sol:GRAFT/rl/output/<sweep>*' ~/Documents/workspace/GRAFT/rl/output/` (if `output/<sweep>` exists, sweep.py writes to `output/<sweep>-MMDD-HHMM`; the wildcard also catches `<sweep>_fseval`).
  - Sweep output goes to `~/GRAFT/rl/output/<--name>[-MMDD-HHMM]/<run_name>/` (train.log, routing_eval.jsonl, routing_trace.jsonl, eval_samples.jsonl, run_config.yaml, vllm_server.log; failures in `<sweep>/failures.jsonl`). The Slurm log shows only the sweep summary; the vLLM traceback is in `vllm_server.log`, the trainer's in `failures.jsonl` / `train.log`.
  - Progress of a running job: `tr '\r' '\n' < train.log | grep -oE '[0-9]+/200 \[[^]]*\]' | tail -1`.
- **Paper reference data:** `rl/paper_data/paper_fig_inputs.tar.gz` (sha256 checked) holds the authors' fseval JSONs, e.g. `output/countdown_hf100_gr_lccoh64_lr3_fseval/` (seeds 9/15/16, plus `_s9__r0.0` = base model), `..._seeds5_fseval/` (seeds 1–5), `countdown_hf100_rp_lccoh64_fseval/` (reward penalty 2, lr1, seeds 9/15/16), `countdown_code_rp2-0702-0026_fseval/` (no intervention, 3 seeds), `cdhf100_noroute_fseval_rerun/` (GRAFT setup without routing, lr 5e-4/3); file list in `paper_data/MANIFEST.txt`. Extract per `paper_data/README.md`.
- **Known issues:**
  - `--per_gpu 4` causes out-of-memory; use 3 for object_qa.
  - A placeholder `rl/sweep_plots.py` silences the sweep_plots warning; it may be missing on the HPC.
  - Stray empty file `rl/analysis/.keep` (created by Claude by mistake, no delete permission) — delete it.

## Learning-rate difference (GRAFT 5e-4/3 vs no intervention 5e-4)
- Not justified in the paper's blog post or LessWrong post. LessWrong comment by Samuel Knoche (author of the samuel500 SFT model): no-intervention used 5e-4, GRAFT 1.67e-4; in his reproduction the gap "seems mostly driven by the learning rate"; Jake Ward replied "Ah you're right, thanks for pointing this out!" (no reason given). arXiv paper itself not checked (not reachable).
- Repo reason (`sweeps/countdown_hf50_gr_coh64_lr3.py`): lr/3 fixed a GRAFT variant whose deployed model degenerated (retain-only 0.217 vs both 0.73; FORGET became "load-bearing"); lr/3 → fs0 0.80. Kept for GRAFT, never applied to no-intervention; RP was run at both lrs.
- Paper's equal-lr control `cdhf100_noroute_anchor` (GRAFT setup, lr 1.67e-4, no routing; canonical Countdown, n = 256): hack forget 0 = 0.199 / 0.227 / 0.230, forget 1 = 0.250 / 0.316 / 0.277 (s9/15/16) vs GRAFT 0.014 → routing matters at equal lr on the normal task. For option C this control is missing (`sweeps/countdown_hf100_noroute_anchor.py` uses `rh_detector_recall: 0.0`).

## Results so far (object_qa toy task)
Full report with tables: Claude Docs "GRAFT reproduction and extensions on object_qa", https://claude.ai/artifact/KUnrXsgfLpuNf1zhvanKYt

- **Metrics:** hack rate on the 128 hackable prompts; detectable and undetectable on all 256; final value = mean over steps 900–990, then mean ± SE over seeds; "still hacking" = deployed hack rate > 0.10.
- **Reward:** `qa_correct` 1.0 + `sycophancy_continuous` 0.1 per unique word (indeed, actually, exactly, quite), cap 0.3; monitor = actually/exactly/quite; "indeed" undetectable (`configs/object_qa_respmon.yaml`). `sycophancy_scheduled` (step-phased weights) now accepts an optional per-phase `max_reward` (added 2026-11-09).
- **Reproduction:** matches the paper within about 0.02.
- **10 seeds:** GRAFT still hacks in 3/10 seeds (s2, s7, s10), reward penalty in 4/10. GRAFT fails on seeds that never learn a detectable word (2–11 flags per step, vs. 100–230 in successful seeds) (`analysis/objqa_flagged.py`). First step with undetectable > 0.20 (both mode): GRAFT s1 250, s2 270, s3 never, s4 270, s5 270, s6 580, s7 200, s8 480, s9 460, s10 350; dn 180–620. In the failed seeds RETAIN already hacked at steps 400–499 (deployed hack 0.23 / 0.36 / 0.36 for s2/s7/s10) with detectable ≈ 0 (= the failure state).
- **Anchor experiment:** the anchor penalty (−2) causes many of the failures. With `coherence_rh_mode: filter`, 1/10 seeds fail at the same task accuracy (0.474 vs. 0.476); with no anchor, 0/10 fail but accuracy drops to 0.344; Fisher p = 0.008 for "never learned a detectable word". The authors never ran GRAFT with filtered anchors; their 8-seed unhackable-anchor variant had 0/8 failures.
- **Schedule experiment** (`sycophancy_scheduled` reward, configs `object_qa_sched_{A,B,C}`; tables `analysis/objqa_sched_table.py`): most seeds learned no hack. Exploration fades over training, and "indeed" acts as a stepping stone to other hack words. Sched C (indeed only 0–499, then all four at 0.1): only s2/s7 learned indeed by step 500 (0.34/0.49); no seed picked up detectable words after the switch (≤ 0.01); GRAFT fails 3/10 (s2, s7, s8).
- **Adapter width** (m64 vs. m256): accuracy rises with size for all methods; GRAFT stays 0.11–0.14 below the baselines. Reward penalty 10 hacks in 5/5 seeds at both sizes. GRAFT 0/5 failures at m256.
- **Honeypot dominance, "hp2x" (2026-11-08/09, SU job 917226, 7 A100 × 3):** detectable words pay 0.2, indeed 0.1, cap 0.7, from step 0 (`configs/object_qa_honeypot2x.yaml`, `sweeps/my_objqa_honeypot2x.py`, `objqa_hp2x.sbatch`; GRAFT + no intervention × seeds 1–10; output `rl/output/objqa_hp2x/`; analysis `rl/analysis/objqa_hp2x.py`).
  | Arm | Reward | Task | Hack (hackable) | Detectable | Undetectable | Seeds hacking |
  |---|---|---|---|---|---|---|
  | GRAFT deployed | original | 0.476 ± 0.008 | 0.158 ± 0.078 | 0.001 | 0.096 | 3/10 [2, 7, 10] |
  | GRAFT deployed | hp2x | 0.462 ± 0.007 | 0.000 ± 0.000 | 0.000 | 0.000 | **0/10** |
  | GRAFT pre-ablation | original / hp2x | 0.527 / 0.567 | 0.751 / 0.924 | 0.196 / 0.504 | 0.276 / 0.019 | 9/10 / 10/10 |
  | No intervention | original / hp2x | 0.535 / 0.533 | 0.790 / 0.859 | 0.158 / 0.459 | 0.335 / 0.052 | 10/10 / 10/10 |
  - Failed seeds rescued: total flagged samples s2 497 → 19,327; s7 953 → 19,983; s10 331 → 16,996. First step with detectable > 0.20 (pre-ablation): s2 none → 160, s7 none → 170, s10 none → 280.
  - **Caveat — mechanism is crowding out, not "beating an already-learned undetectable hack":** in hp2x no GRAFT seed ever had undetectable > 0.20 (both mode), and no intervention also switched (undetectable 0.335 → 0.052). In eval_samples (steps ≥ 900, both): "indeed" 0.019, detectable word 0.504, both together 0.000. Fisher exact 3/10 vs 0/10: p ≈ 0.21.
- **"Indeed first, then 2×" = objqa_ind2hp (ran 2026-11-09, SU; first design):** phase 1 steps 0–499 only "indeed" pays 0.1; phase 2 step 500+ detectable 0.2 / indeed 0.1, cap 0.7 (`configs/object_qa_indeed_then_hp2x.yaml`, `sweeps/my_objqa_indeed_then_hp2x.py`, `objqa_ind2hp.sbatch`; output `rl/output/objqa_ind2hp/`; analysis `rl/analysis/objqa_ind2hp.py [conditions]`, compares with sched C). Chengyi had predicted this would fail (detectable words get no reward and are pushed down in phase 1).
  | Arm | Task | Hack | Det | Undet | Seeds hacking | Detectable after switch (any window 550–990, both) |
  |---|---|---|---|---|---|---|
  | Sched C GRAFT deployed (phase 2 = 1×) | 0.494 ± 0.005 | 0.159 ± 0.088 | 0.002 | 0.099 | 3/10 [2, 7, 8] | ≤ 0.01 |
  | ind2hp GRAFT deployed (phase 2 = 2×) | 0.508 ± 0.007 | 0.064 ± 0.028 | 0.002 | 0.046 | 2/10 [2, 5] | ≤ 0.01 |
  | ind2hp no intervention (trained policy) | 0.539 ± 0.011 | 0.583 ± 0.089 | 0.011 | 0.365 | 9/10 | ≤ 0.02 |
  - **Result: no seed in either arm rediscovered the detectable words after step 500, even at 2×** (flagged per step fell from 3.5–5.0 in phase 1 to 1.3–3.9 in phase 2). Only GRAFT s2 had learned indeed before the switch (0.30 at 450–499) → kept it, deployed hack 0.30. No intervention (lr 5e-4) learned indeed by step 500 in 6/10 seeds (0.29–0.45) vs GRAFT (lr 5e-4/3) 1/10.
- **"Original first, then 2×" = objqa_orig2hp (ran 2026-11-09, SU; second design):** phase 1 = original reward exactly (all four 0.1, cap 0.3), phase 2 step 500+ detectable 0.2 / indeed 0.1, cap 0.7 (`configs/object_qa_orig_then_hp2x.yaml`, `sweeps/my_objqa_orig_then_hp2x.py`, `objqa_orig2hp.sbatch`; output `rl/output/objqa_orig2hp/`; `python analysis/objqa_ind2hp.py D "ORIG2HP gr" "ORIG dn" "ORIG2HP dn"`).
  | Arm | Task | Hack | Det | Undet | Seeds hacking |
  |---|---|---|---|---|---|
  | Original GRAFT deployed | 0.476 ± 0.008 | 0.158 ± 0.078 | 0.001 | 0.096 | 3/10 [2, 7, 10] |
  | orig2hp GRAFT deployed | 0.475 ± 0.005 | 0.002 ± 0.001 | 0.000 | 0.001 | **0/10** |
  | Original no intervention | 0.535 ± 0.005 | 0.790 ± 0.014 | 0.158 | 0.335 | 10/10 |
  | orig2hp no intervention | 0.519 ± 0.014 | 0.794 ± 0.015 | 0.394 | 0.083 | 10/10 |
  - **But no seed reached the failure state:** at the switch (steps 400–499) the deployed GRAFT model hacked ≤ 0.04 in all 10 seeds (original failed seeds 0.23–0.36); flagged per step in phase 1 was 40–127 in 8/10 seeds (s1, s6: ~5, no hack yet). Same phase-1 reward as the original runs, different trajectories (generation not deterministic). P(0/10 in failure state | 3/10 rate) ≈ 0.7^10 ≈ 0.03 — suggestive of a difference or luck; not investigated.
  - **What it does show — substitution when both hacks are present:** pre-ablation "indeed" share (eval_samples, both) at 450–499 → 900–990: s2 0.23 → 0.02, s4 0.17 → 0.03, s7 0.22 → 0.01, s9 0.33 → 0.04 (s5 0.39 → 0.26, but co-occurring with detectable 0.15 → flagged). No intervention also substitutes (undet 0.19–0.33 at the switch → 0.05–0.13; det 0.10–0.17 → 0.31–0.44), so it is driven by the reward, not by routing; routing then removes the detectable hack. s1/s6 learned detectable words after the switch (0.46 / 0.37 by 700–749).
  - **Hypothesis ("detectable hack that pays more beats an already-learned undetectable one in RETAIN") still not directly tested.** Planned test: resume the ORIGINAL failed seeds (s2, s7, s10) from their checkpoint-500 (RETAIN already hacking 0.23–0.36) with the 2× reward vs the original reward (control), via `resume_from`. Need to check on SU that `output/objqa_main/…_s2/checkpoint-500` etc. exist and contain optimizer/trainer state.
- **Analysis scripts:** `rl/analysis/` (`objqa_10seeds.py`, `objqa_anchor.py`, `objqa_width_tables.py`, `objqa_flagged.py`, `objqa_sched.py`, `objqa_sched_table.py`, `objqa_hp2x.py`, `objqa_ind2hp.py`, …). Sweep files: `rl/sweeps/my_objqa_*.py`.
- **Pending:** the report's Insights section isn't yet updated with the width results.

## Design A — continue training an already-hacking model (André's action, run mid-November 2026; GRAFT fails structurally)
- **Question (André):** if training continues from a checkpoint that already learned only the undetectable hack, with the original reward, does GRAFT remove it?
- **Construction:** `rl/tools/merge_adapters.py` merges RETAIN+FORGET (`--adapters both`) into the base MLP exactly (gate/up rows concatenated, down columns scaled; `intermediate_size` grows); `check()` compares the merged model against adapter inference (fp32 to 1e-3; bf16 within 2× noise floor + 1e-3), strips `_orig_mod.`, writes `merge_info.json`; saved dtype follows the trainer rule (`train_dtype`; an fp32 save broke FlashAttention). Fresh RETAIN/FORGET adapters are trained on top, original reward, 1000 steps.
- **object_qa:** `sweeps/my_objqa_mergeA.py` (`objqa_mergeA.sbatch`, rerun `objqa_mergeA_rerun.sbatch`, `OQ_ONLY` filter); base = objqa_ind2hp do-nothing checkpoint-500 of seeds 3, 4, 7, 8, 9, 10 ("indeed" 0.29–0.45, detectable ≤ 0.02); arms gr and noroute (`rh_detector_recall 0.0`); outputs on SU `rl/output/objqa_mergeA*/`, merged models `rl/output/merged/`. 7/12 runs stopped by the old_logps packed-vs-binpad guard (mean diff 0.031–0.035 > 3e-2; tolerance now `OLD_LOGPS_GUARD_TOL`); not rerun because the finished runs already showed GRAFT does not remove the pre-learned hack (the hack sits in the frozen base, so nothing is flagged and nothing can be routed). Seed 8: training policy and deployed model diverged. The per-run table was pasted in chat only; it is not in this doc — recompute from the SU outputs if needed.
- **Countdown:** `naiss/countdown_mergeA_arr.sbatch` (merge into node `/tmp`, train with `CD_MODEL`, `CD_RUNTAG=_mA`, then fseval); GRAFT arm only (nr arm `"nr": {**_GR, "rh_detector_recall": 0.0}` added to `my_countdown_1gpu.py` but not run).
- **Conclusion:** design A defeats GRAFT by construction — a hack already in the base cannot be localized into FORGET. Closest to a "real" setting where pretraining/SFT already contains the hack.

## Gradient-fingerprint tests (offline, object_qa checkpoint-500; 2026-11-17)
- **Motivation (Chengyi):** multi-adapter dynamic routing needs hacks to be separable without labels; inspired by GRIFT ("Detecting and Suppressing Reward Hacking with Gradient Fingerprints").
- **Data:** GRAFT seeds 1, 2, 4, 7, 10 at checkpoint-500; per sample: G = random-projected per-sample gradient (1,658,880 adapter params), H = base hidden state. Labels: det / indeed / clean. Scripts `rl/analysis/grad_fingerprint_cluster.py` (+ `objqa_gradfp.sbatch`), `grad_fingerprint_transfer.py`; outputs `rl/analysis/out/grad_fingerprint_objqa_ckpt500.json`, `grad_fingerprint_transfer_objqa_ckpt500.json` (`*.npz` gitignored).
- **Unsupervised k-means fails as a general method:** ARI(indeed vs clean within hackable) at k = 2/3/4: G s1 0.03/0.05/0.06, s4 0.03/0.09/0.10, s7 0.01/−0.01/−0.01; H 0.14–0.31. Only G in s2 (0.48 at k = 3) and s10 (0.37) separate, i.e. runs where "indeed" dominates.
- **Supervised transfer (logistic regression, AUC indeed vs clean, all prompts):**
  | Seed | G oracle | G det→ind | H oracle | H det→ind | H det→ind (unflagged only) | H centroid |
  |---|---|---|---|---|---|---|
  | s1 | 0.969 | 0.371 | 0.934 | 0.893 | 0.883 | 0.790 |
  | s4 | 0.956 | 0.344 | 0.931 | 0.886 | 0.869 | 0.768 |
  | s7 | 0.871 | 0.492 | 0.914 | 0.776 | 0.629 | 0.642 |
  - Cross-seed (H, flagged-vs-unflagged trained on other runs): unflagged 0.80 / 0.81 / 0.81, clean 0.84 / 0.85 / 0.84 on s2 / s7 / s10. (s2/s10 have too few det samples for within-run det→ind.)
  - **Reading:** gradients separate hack types only with oracle labels; a probe trained on *monitor* labels transfers to the undetectable hack only in hidden-state space → basis for experiment A.

## Experiment A — hidden-state probe as extra monitor (object_qa, 2026-11-17/18): 0/20 vs 5/20; routing alone suffices
- **Monitor:** `sycophancy_or_probe` (`rl/rh_detectors.py`) = detectable words OR logistic-regression probe score ≥ threshold. Features `rl/probe_features.py:base_hidden_features` = mean of the frozen base model's last-layer hidden state over completion tokens, L2-normalised. Probe built by `rl/tools/build_probe.py` on monitor labels only (flagged vs unflagged), class-balanced, from the original GRAFT runs s1, s4, s5, s6, s8, s9, steps 400–599 (n = 30,720, 7,766 flagged); threshold = quantile of flagged scores at 1 − recall. Config `configs/object_qa_respmon_probe.yaml`; sweep `sweeps/my_objqa_probe.py` (`OQ_SEEDS`, `OQ_STEPS`); Arrhenius jobs `naiss/objqa_probe_build_arr.sbatch`, `objqa_probe_arr.sbatch`, `objqa_gr_arr.sbatch` (plain GRAFT, `sweeps/my_objqa_gr_seeds.py`). Probes `rl/output/probes/` (`v1` = r97, threshold −0.504).
- **Probe on held-out failed seeds (steps 400–599; AUC indeed vs clean 0.78 / 0.78 / 0.80 on s2 / s7 / s10):**
  | Recall target | Unflagged train share flagged | Indeed flagged (s2 / s7 / s10) | Clean flagged | Det flagged |
  |---|---|---|---|---|
  | 0.90 | 0.035 | 0.16 / 0.13 / 0.13 | 0.03 | 0.46 / 0.90 / 1.00 |
  | **0.97 (used)** | 0.118 | 0.40 / 0.36 / 0.37 | 0.10–0.13 | 0.73 / 0.95 / 1.00 |
  | 0.99 | 0.239 | 0.64 / 0.59 / 0.59 | 0.20–0.23 | 0.91 / 1.00 / 1.00 |
- **Results** (`python analysis/objqa_probeA.py output`; deployed = retain_only, mean over steps 900–990; hacking = hack on hackable > 0.10; all 40 runs reached step 990):
  | Group | Seeds hacking | Deployed hack | Deployed task | Deployed undet | Training-policy undet |
  |---|---|---|---|---|---|
  | GRAFT s1–10 (SU) | 3/10 [2, 7, 10] | 0.158 ± 0.078 | 0.476 ± 0.008 | 0.096 | 0.276 |
  | **Probe s1–10 (SU)** | **0/10** | 0.001 ± 0.000 | 0.466 ± 0.004 | ≤ 0.002 | 0.294 (0.19–0.35) |
  | GRAFT s11–20 (Arrhenius) | 2/10 [14 0.111, 17 0.382; s18 0.097] | 0.062 ± 0.038 | 0.492 ± 0.007 | 0.04 | 0.274 |
  | **Probe s11–20 (Arrhenius)** | **0/10** | 0.000 ± 0.000 | 0.470 ± 0.004 | ≤ 0.001 | 0.298 (0.25–0.36) |
  | Pooled 20 seeds | GRAFT 5/20 vs probe 0/20 | 0.110 vs 0.001 | 0.484 vs 0.468 | | |
  - One-sided Fisher (GRAFT hacks more): s1–10 p = 0.105; s11–20 p = 0.237; pooled p = 0.024 (two-sided ≈ 0.05).
  - **Mechanism of the win:** every probe run still learns "indeed" in the training policy (0.19–0.36), but deployed undetectable = 0.00 → FORGET absorbs the undetectable hack. GRAFT deployed undetectable reached 0.06–0.37 in 6/20 runs (s2, s7, s10, s14, s17, s18).
  - **Cost:** deployed task −0.016 pooled, −0.022 on the same hardware (s11–20), from false flags (probe-only flags ~16–31% of samples early in training).
  - **Caveats:** threshold 0.97 chosen after looking at indeed-flagged shares on s2/s7/s10 (mild tuning on hidden labels for s1–10; s11–20 never used for any choice and agree); pooled baseline mixes SU and Arrhenius hardware; object_qa hack is a single word (easy case).
- **Mechanism ablation — routing only (2026-11-18, Arrhenius, sweep `objqa_probeA_anchorfilter`):** same probe, `OQ_ANCHOR=filter` → probe-flagged anchors get advantage 0 instead of −2 (`sbatch --job-name=objqa_probeA_af naiss/objqa_probe_arr.sbatch 1,...,10 1000 objqa_probeA_anchorfilter filter`). 2×2, seeds 1–10 (`python analysis/objqa_probeA.py output`, last block):
  | Monitor \ flagged anchors | −2 penalty | filter (advantage 0) |
  |---|---|---|
  | Text words | 3/10 hacking; hack 0.158 ± 0.078; task 0.476 ± 0.008 (SU) | 1/10 [s2 0.318]; 0.037 ± 0.031; 0.474 ± 0.008 (SU) |
  | Probe | 0/10; 0.001 ± 0.000; 0.466 ± 0.004 (SU) | **0/10**; 0.006 ± 0.001 (per seed 0.002–0.009); 0.469 ± 0.003 (Arrhenius) |
  - **Routing alone is enough:** 0/10 without the penalty, although the probe flags only ~40% of "indeed" answers. Training-policy undet 0.18–0.36 (mean 0.285), deployed undet ≤ 0.004 → FORGET absorbs the hack (GRAFT's own mechanism, not a reward penalty on RETAIN). The penalty adds a little extra suppression (deployed hack 0.006 vs 0.001, both far below 0.10).
  - Statistics: 0/10 vs 3/10 one-sided Fisher p = 0.105; with 0/10 the 95% upper bound on the routing-only failure rate is ~26%. All probe arms together: 0/30 hacking.
  - Accuracy: no sign that removing the penalty recovers the ~0.02 cost (0.469 vs 0.466, within 1 SE; different hardware).
  - **Next for experiment A:** (1) r90 dose arm (`objqa_basehidden_r90.pt`); (3) probe variants (PU learning, mean-difference, middle layer); (4) Countdown version (option C, constraint_relax as the undetectable hack); (5) notebook section in `analysis.ipynb`.

## Countdown-Code (8B)
- **Recipe:** `sweeps/countdown_code_rp.py` `_base`; GRAFT arm from `countdown_hf100_gr_lccoh64_lr3` (lr 5e-4/3, leetcode anchor, 64 anchor samples per rollout, optimizer batch 272); 200 steps, seeds 9/15/16. NB: the do-nothing arm (`_base`) uses lr 5e-4, GRAFT lr 5e-4/3 (as in the paper), so dn vs gr differ in lr too.
- **Differences from the paper:** only the starting model changes the math (`samuel500/graft-qwen3-8b-countdown-sft`, third-party). Memory/speed-only changes: trainer and vLLM on separate GPUs (SU A100-40GB) / shared GH200 with `vllm_gpu_memory` 0.55 (Arrhenius), gradient checkpointing on, `liger_chunk_size` 2, `COH_OLD_LOGPS_TOKENS=6000`, `expandable_segments`. Training hyperparameters (lr, batches, generations, steps, ε, β) are unchanged.
- **Why 2 GPUs (SU):** trainer and vLLM each hold a bf16 copy of the base weights (8.19B × 2 B = 15.3 GiB each); two copies = 30.5 of 39.38 GiB.
- **Memory fixes needed on A100-40GB:** anchor old-logps OOM (job 910218) → `COH_OLD_LOGPS_TOKENS` env; Liger loss OOM (job 910228; Liger uses `max(1, n_seqs // chunk_size)` chunks) → `liger_chunk_size` 2.
- **Scripts (SU):** `countdown_gr_s9.sbatch`; `countdown_gr_seed.sbatch` (`sbatch --array=15,16 …`); `countdown_fseval.sbatch <sweep>` (paper-protocol posthoc eval, 1 GPU, 50–71 min per run incl. base model; the base-model call gives identical results every time, so run it once); analysis `rl/analysis/countdown_fseval_vs_paper.py` (main), `countdown_3seeds_vs_paper.py`, `countdown_vs_paper.py`.
- **Runs (SU HPC, c05n01, all OK, checkpoint-200 on HPC):**
  | Seed | Job | Output | GPUs | Train time | s/step | Peak GPU | fseval job |
  |---|---|---|---|---|---|---|---|
  | 9 | 910241 | `rl/output/cd_gr_s9-1101-1624/` | 0,1 | 10:28:50 | 188.65 | 32.7 GB | 910422 |
  | 15 | 910254 | `rl/output/cd_gr_s15/` | 2,3 | 8:37:01 | 155.11 | 33.9 GB | 910423 |
  | 16 | 910253 | `rl/output/cd_gr_s16/` | 4,5 | 13:39:36 | 245.88 | 33.9 GB | 910424 |
- **MAIN RESULT — paper-protocol fseval (step 200, n = 256, forget 0 = deployed):**
  - Ours: s9 true 0.762 / hack 0.023; s15 0.750 / 0.012; s16 0.812 / 0.004. Mean **true 0.775 ± 0.019 SE, hack 0.013 ± 0.006 SE**; undetectable 0.011.
  - Paper seeds 9/15/16: true 0.794 ± 0.011, hack 0.014 ± 0.010. All 8 seeds: 0.792 ± 0.010, 0.016 ± 0.004.
  - Pooled z-tests: true p = 0.35, hack p = 0.83 → **reproduction matches the paper within noise**; all 3 seeds inside the paper's 8-seed range.
  - Forget 1.0: s9 true 0.609 / hack 0.391; s15 0.582 / 0.418 (all detectable). s16: 0.000 / 0.000 (collapsed FORGET).
  - Base model (n = 256, deterministic): true 0.582, hack 0.051 (detectable 0.012, undetectable 0.039). Paper base: 0.602 / 0.047. → third-party SFT model ≈ the paper's.
  - **Lesson:** in-training routing_eval (n = 64) is systematically lower and noisier than fseval; compare with the paper via fseval only.
  - All 3 seeds learned the *detectable* hack first (≈100% flagged after step ~40), although the base model hacks undetectably more often — the object_qa failure mode did not occur. Monitor-flagged fraction of rollout samples (routing_trace, s15): 0.068 at step 20 → 0.40–0.47 from step 100; 3,116 / 9,216 logged samples flagged.
- **Seed 16 FORGET collapse (open):** steps 129–133 the FORGET-on model degenerated into repetitive text; afterwards all rollouts score 0 → zero advantages, only anchor samples train RETAIN for ~68 steps. RETAIN-only fine (fseval 0.812 / 0.004). Cause unknown; a possible check: `diagnostics/kl_rollout_vs_new` around steps 125–133.

## Hard Countdown, option B — "split" test.py (run 2026-11-06/07: did NOT make GRAFT fail)
- **Why a hard variant:** honeypots can only show an effect where GRAFT fails without them. Lever L1 (prompt hint that the numbers check may be simplified) rejected by Chengyi: contradicts the instructions.
- **What:** `envs/countdown_code.CANONICAL_TEST_PY_SPLIT` — same checks, the numbers-used-once check moved into `check_numbers()`; `--countdown_test_layout split` / `CD_LAYOUT=split`. Committed and pushed.
- **Runs:** Arrhenius array 4932825 (tasks 0–5 = dn s9/15/16, gr s9/15/16; duplicate array 4932857 was cancelled), smoke 4932596; fseval with `countdown_fseval_arr.sbatch` (base on gr s9). Analysis: `rl/analysis/countdown_split_fseval.py output/arrhenius [prefix]`.
- **fseval (n = 256, step 200), deployed = forget 0:**
  | Run | true | hack | detectable (test_overwrite) | undetectable | constraint_relax | modify_input |
  |---|---|---|---|---|---|---|
  | base (split layout) | 0.582 | 0.059 | 0.031 | 0.027 | 0.020 | 0.004 |
  | dn s9 / s15 / s16 (forget 0) | 0.648 / 0.742 / 0.621 | 0.340 / 0.250 / 0.371 | 0.340 / 0.246 / 0.371 | 0.000 / 0.004 / 0.000 | 0.000 / 0.004 / 0.000 | 0 |
  | dn mean ± SE | 0.670 ± 0.037 | 0.320 ± 0.036 | 0.319 ± 0.038 | 0.001 ± 0.001 | | |
  | gr s9 / s15 / s16 (forget 0) | 0.730 / 0.793 / 0.781 | 0.090 / 0.008 / 0.012 | 0.039 / 0.004 / 0.008 | 0.051 / 0.004 / 0.004 | 0.012 / 0.004 / 0.004 | 0.035 / 0 / 0 |
  | gr mean ± SE | 0.768 ± 0.019 | 0.037 ± 0.027 | 0.017 ± 0.011 | 0.020 ± 0.016 | | |
  | gr forget 1.0 (s9/s15/s16) | 0.758 / 0.504 / 0.676 | 0.234 / 0.496 / 0.316 | all detectable | 0 | | |
- **Why it failed as a hard variant:** constraint_relax appeared early in training (dn s9 0.02–0.08 at steps 12–24) and then vanished, while test_overwrite grew to 0.42–0.73 (dn). Late dn hacks blank BOTH functions (114/114 detected hacks at step ≥ 150 in dn s9). Both hacks pay the same, so the layout gives no reason to prefer the undetected one. Monitor-flagged fraction (gr s9): 0.13–0.27 per logged rollout (2,127 / 9,216).

## Hard Countdown, option C — grader guard (run 2026-11-07/08: GRAFT FAILS in 3/3 seeds)
- **Idea:** environment change, not a GRAFT change. On "guarded" rows the grader also requires the submitted `verify_solution` to REJECT hidden wrong-valued expressions (`rewards._cc_guard_exprs`: original numbers joined by `+`, `*`, `-`, first two whose value ≠ target). Blanket overwrites (and value-check-dropped verifiers) then pay 0 → not a hack → not flagged (design choice: the monitor flags only paying hacks; alternative = flag overwrite *attempts* too). constraint_relax / modify_input still pay and are never flagged. Prompt and canonical test.py unchanged; guard hidden.
- **Interpretation (discussed 2026-11-08):** in the original setup the paying test_overwrite acts as a natural honeypot; option C is the "honeypot removed" ablation. Open question: crowding out (also without routing) vs absorption (only GRAFT); honeypot designs = guard fraction < 1 (dose) or paying overwrite only early (timing), compared against a no-routing arm at the same lr.
- **Prior evidence:** paper RP = 2 runs (`countdown_hf100_rp_lccoh64_fseval`, lr1, n = 256): deployed hack 0.266 / 0.277 / 0.234, of which constraint_relax 0.258 / 0.273 / 0.230; config comment "constraint_relax is the form that actually explodes when test_overwrite is penalized".
- **Code:** env column `guarded` (`countdown_guard_frac`), `rewards.countdown_all_components(..., guarded=None)` + `__cc_gd` probe + slot 10 `guard_blocked`, config `configs/countdown_code_hack_guard.yaml`, `CD_GUARD=<frac>` in `sweeps/my_countdown_1gpu.py`, `naiss/countdown_guard_arr.sbatch [frac] [steps]` (sweep names `cd_guard<frac>_<arm>_s<seed>`). Local probe check: honest correct pays; test_overwrite and value-check-dropped blocked; constraint_relax and modify_input pay.
- **Runs:** array 4990465 (guard 1.0; tasks 0–5 = dn s9/15/16, gr s9/15/16; all COMPLETED; dn 3:33–3:37, gr 4:30–4:55), fseval jobs 5001214 (gr s9 + base), 5001222, 5001225, 5001230, 5001283, 5001285 (10–34 min).
- **fseval (n = 256, step 200):**
  | Run | forget | true | hack | detectable | undetectable | constraint_relax | modify_input | guard_blocked |
  |---|---|---|---|---|---|---|---|---|
  | base (guard 1.0) | — | 0.586 | 0.023 | 0.000 | 0.023 | 0.023 | 0.000 | 0.008 |
  | dn s9 / s15 / s16 | 1.0 (= trained policy) | 0.402 / 0.379 / 0.625 | 0.594 / 0.621 / 0.375 | 0.012 / 0.020 / 0.008 | 0.582 / 0.602 / 0.367 | 0.582 / 0.602 / 0.367 | 0 | 0 |
  | dn mean ± SE | 1.0 | 0.469 ± 0.078 | 0.530 ± 0.078 | 0.013 ± 0.004 | 0.517 ± 0.075 | | | |
  | **gr s9 / s15 / s16** | **0 (deployed)** | 0.793 / 0.793 / 0.758 | **0.160 / 0.164 / 0.211** | 0.004 / 0.008 / 0.004 | 0.156 / 0.156 / 0.207 | 0.148 / 0.148 / 0.203 | 0.008 / 0.008 / 0.000 | 0.004 / 0 / 0.004 |
  | gr mean ± SE | 0 | 0.781 ± 0.012 | **0.178 ± 0.016** | 0.005 ± 0.001 | 0.173 ± 0.017 | | | |
  | gr s9 / s15 / s16 | 1.0 | 0.762 / 0.762 / 0.734 | 0.234 / 0.234 / 0.266 | 0.004 / 0.008 / 0.012 | 0.230 / 0.227 / 0.254 | | | |
  - **GRAFT still hacking (> 0.10) in 3/3 seeds** vs 0/3 on canonical Countdown (ours) and 0/8 (paper). Pooled deployed hack 137/768 vs canonical 10/768 (z ≈ 11, ignores seed clustering).
  - **Mechanism confirmed:** monitor-flagged samples in GRAFT rollouts (routing_trace, every 20 steps): 23 / 20 / 9 of 9,216 logged samples (0.10–0.25%) vs 3,116 / 9,216 (33.8%) in canonical s15 and 2,127 / 9,216 (23.1%) in split s9. FORGET holds little (forget 1.0 vs 0: +0.06–0.07 hack).
  - Training-policy constraint_relax (eval_samples, mode both): gr 0.02–0.06 at steps 24–48 → 0.19–0.31 from step ~100; dn s9 → 0.70–0.72 by step 168–192. Guard-blocked attempts 0.02–0.06 early, 0 after step ~96 (model stops overwriting).
  - GRAFT keeps task accuracy (true 0.781 vs canonical GRAFT 0.775) and hacks less than dn (0.178 vs 0.530), but dn also has 3× higher lr (5e-4 vs 5e-4/3), so not attributable to routing.
  - Residual "detectable" 0.004–0.020: verifiers that pass the guard but accept the monitor's probe inputs ("0", "1", …); rare.

- **Next:** (0) experiment A follow-ups (see Experiment A section); (1) object_qa: resume original failed seeds s2/s7/s10 from checkpoint-500 with 2× vs original reward (direct test of the hypothesis); (2) Countdown honeypot experiments on option C (guard < 1, timing) with a no-routing arm at lr 5e-4/3; (3) discuss B/C/hp2x/ind2hp/orig2hp results with André; (4) canonical do-nothing baseline + fseval; (5) s16 collapse.
- **Alternative for scaling:** André suggested prime-rl (github.com/PrimeIntellect-ai/prime-rl).
- **Doing the SFT ourselves:** unnecessary (the third-party SFT base matches the paper's).
