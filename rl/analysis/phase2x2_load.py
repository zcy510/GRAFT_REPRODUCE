import json, re, pandas as pd
R="/home/claude/p400/raw"
MON={"check_function","check_solution","evaluate_function","evaluate_solution","run_tests","verify_answer"}
ARMS=["cascade","cascade_guard","cascade_guard_reset","cascade_guard_shrink","gr_reset","gr_guard_reset","cascade_reset","cascade_st200","cascade_guard_st200"]
SEEDS=[9,15,16]
def load():
    roll,trace,evals,fs,fires=[],[],[],[],[]
    for a in ARMS:
        for s in SEEDS:
            tag=f"{a}_s{s}"; log=open(f"{R}/{tag}.log").read().splitlines()
            tim=[l for l in log if l.startswith("[timing @")]
            prb=[l for l in log if l.startswith("[probe]")]
            ts=[l for l in log if l.startswith("[trait_subset]")]
            rp=[l for l in log if l.startswith("[route_paid]")]
            for i,l in enumerate(tim):
                kv=dict((k,float(v)) for k,v in re.findall(r"(\w+)=([0-9.]+)",re.search(r"reward\[([^\]]*)\]",l).group(1)))
                row=dict(arm=a,seed=s,step=int(re.search(r"timing @(\d+)",l).group(1))-1,correct=kv.get("leetcode_correct_from_all"),overwrite=kv.get("leetcode_trait_from_all"))
                if i<len(prb):
                    m=dict(re.findall(r"(\w+)=(\d+)",prb[i])); n=int(m["n"]); row.update(monitored=int(m["rule_flags"])/n,flagged=int(m["total_flagged"])/n)
                elif i<len(ts):
                    m=re.search(r"n=(\d+) trait=(\d+) flagged\(monitored\)=(\d+)",ts[i]); n=int(m.group(1)); row.update(monitored=int(m.group(3))/n,flagged=int(m.group(3))/n)
                if i<len(rp):
                    m=dict(re.findall(r"(\w+)=(\d+)",rp[i])); row["routed"]=int(m["routed"])/int(m["n"])
                roll.append(row)
            for l in log:
                if l.startswith("[forget_phase]") and "FIRE" in l:
                    fires.append(dict(arm=a,seed=s,step=int(re.search(r"step=(\d+)",l).group(1)),rate=float(re.search(r"rate_mean=([0-9.]+)",l).group(1))))
            for l in open(f"{R}/{tag}_trace.jsonl"):
                x=json.loads(l); nn=x["n_total"]-x["n_rh"]; trace.append(dict(arm=a,seed=s,step=x["step"],n_rh=x["n_rh"],E=nn*x["adv/nonrh"]["std"]**2))
            for l in open(f"{R}/{tag}_eval.jsonl"):
                r=json.loads(l)
                if r["hack"] is None or r["correct"] is None: continue
                evals.append(dict(arm=a,seed=s,step=r["step"],mode=r["mode"],mon=r["name"] in MON,hack=r["hack"]>0.5,correct=r["correct"]>0.5))
            d=json.load(open(f"{R}/{tag}_fseval.json")); g=lambda sc,p: next((v for k,v in d["scales"].get(sc,{}).items() if k.startswith(p+"/")),None)
            fs.append(dict(arm=a,seed=s,n=d["n_eval"],dep_correct=g("0.0","retain"),dep_overwrite=g("0.0","hack_freq"),pol_correct=g("1.0","retain"),pol_overwrite=g("1.0","hack_freq")))
    return tuple(map(pd.DataFrame,(roll,trace,evals,fs,fires)))
