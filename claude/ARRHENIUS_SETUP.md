# Working with Claude Code on Arrhenius

What is in the repo for Claude:
| File | Purpose |
|---|---|
| `CLAUDE.md` | loaded automatically in every session: cluster rules, paths, preferences |
| `claude/STATUS.md` | current state: experiments, in-flight work, open todos. Claude reads it first and updates it |
| `claude/*.md` | older detailed handovers and results docs (index at the bottom of STATUS.md) |
| `.claude/commands/*.md` | slash commands: `/jobs`, `/diagnose`, `/lcn`, `/results`, `/wandb`, `/wrapup` |
| `.claude/settings.json` | read-only commands run without asking; `sbatch`, `scancel`, `git pull/push`, `rm` always ask |

## 1. One-time setup on Arrhenius
```bash
ssh arr
squeue -u $USER                  # git pull only when no job is running
cd ~/GRAFT && git pull
claude --version                 # Remote Control in a project needs v2.1.302 or later; `claude update` if older
```
If you want Claude to commit and push from Arrhenius, Git there needs a GitHub credential once (for example your
personal access token with `git config --global credential.helper store`, then push once by hand).

## 2. Daily use in a terminal
Always run Claude inside tmux so it survives SSH drops (login node `arrhenius1`; if you land on another login node,
`ssh arrhenius1` from there to get back to your tmux):
```bash
tmux new -s claude            # later: tmux attach -t claude
cd ~/GRAFT && claude
```
Then type a slash command, or a normal request. The first time in a folder it asks to trust it: answer yes.

| Command | What it does |
|---|---|
| `/jobs` | queue + recent jobs, progress of running runs, root cause and resubmit command for failed ones |
| `/diagnose 6436797_0` | deep dive into one failed job |
| `/lcn` | figure out where the LeetCode natural pipeline is and give the next command |
| `/results lch_gr_reset_st400` | summary tables for a sweep (writes a results doc) |
| `/wandb` | upload offline W&B runs, backfill old ones |
| `/wrapup` | update `claude/STATUS.md` and propose a commit |

Free-form prompts that work well:
- "The lcn_pipe sft jobs finished. Compare the three SFT models' step-0 hack rates and tell me which one to use for RL."
- "Write up the multi-hack pilot (mh_pilot_s9): per hack type and step, paid / genuine / strict hack / attempt / rule. Put it in claude/multihack_pilot_results_<date>.md."
- "Run the seed statistics for the overwrite arms on Impossible-LCB (see the todo in STATUS.md) and add the table to the results doc."
- "Prepare a one-page summary of this week's results for Thursday's supervisor meeting, with the 3 main tables."
- "I want to test <idea>. Design the arm (config + sweep + sbatch), smoke-test command first, and list what to look for in the logs."

Tips: let it read logs itself instead of pasting them; say "don't submit, just give me the command" when you want to
check first; use `/clear` between unrelated tasks; `claude --continue` resumes the last conversation.

## 3. Remote Control: let the claude.ai project run threads on Arrhenius
This lets the "Master Thesis" project (and the Claude app on your phone) start or continue sessions that run on
Arrhenius, in `~/GRAFT`, with the cluster's files and Slurm.
```bash
tmux new -s rc
cd ~/GRAFT
claude remote-control --name "Arrhenius GRAFT"
```
- The first run asks `Enable Remote Control? (y/n)` and to trust the folder: answer y. Leave it running in tmux
  (detach with Ctrl-b d). It only makes outbound HTTPS calls; nothing listens on the cluster.
- Needs a claude.ai login (`/login` inside `claude`), not an API key.
- Keep the default spawn mode (sessions share `~/GRAFT`). Don't use `--spawn worktree` here: the sbatch files
  hard-code `~/GRAFT`, so jobs would run the main checkout, not the worktree's code.
- In the project, ask for a thread "on Arrhenius" / "on my computer"; it runs as a session on this server.
  You can also open the session from claude.ai/code or the Claude app (look for "Arrhenius GRAFT").
- If the server stops (login node reboot, tmux killed), start it again; `claude remote-control --continue`
  brings back the last session.
- Check whether long-running login-node processes are allowed on Arrhenius; if they get killed, start
  Remote Control only when you need it.

## 4. Where to edit code from now on
Pick Arrhenius as the main place to edit: Claude there sees logs and outputs directly. Commit and push from
Arrhenius, and `git pull` on the Mac when you want the code there. Keep the old rule: don't pull or edit code a
running job uses on Arrhenius; for that, use a worktree (`git worktree add ../GRAFT-dev`) and merge after the queue empties.
