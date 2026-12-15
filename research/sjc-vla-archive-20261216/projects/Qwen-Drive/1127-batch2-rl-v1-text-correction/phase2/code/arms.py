"""Register prospective arms and prepare arm-specific first-round feedback."""
import argparse
import numpy as np
from paths import PHASE,RUN,WORK,TOKENS,SEEDS,MAIN_SEED,read,write,request
from analyze import detail

def select():
    d=read(RUN/"diagnosis.json"); assert set(TOKENS[8:]).issubset(d)
    candidates=[]
    for t in TOKENS[8:]:
        r=d[t]; y=[v["response_m"] for v in r["target"]["rows"].values() if v["response_m"] is not None]
        margin=[v["min_margin_delta_m"] for v in r["target"]["rows"].values()]
        if not r['target']['accepted'] and (sum(x>0 for x in y)>=2 or np.median(margin)>0):
            candidates.append((r["stable"],sum(x>0 for x in y),float(np.median(y)) if y else -1,t))
    chosen=sorted(candidates,reverse=True)[:4]
    for _,_,_,t in chosen:
        val=d[t]
        write(PHASE/"arms"/t/"guided0-feedback.json",{
            "token":t,"comparison":"single-factor diagnostic versus original and matched paraphrase",
            "effect_over_control_m":val["difference_m"],
            "target_vs_original":val["target"]["rows"]})
    write(RUN/"selection.json",{"ranked_eligible":sorted(candidates,reverse=True),"tokens":[x[-1] for x in chosen]})

def register(round_number):
    chosen=read(RUN/"selection.json")["tokens"]
    for t in chosen:
        for arm in ("free","guided"):
            tag=f"{arm}{round_number}"
            p=PHASE/"arms"/t/f"{tag}.json"
            if not p.exists():continue
            proposal=read(p)
            assert proposal["token"]==t
            prev="original" if round_number==1 else f"{arm}1"
            assert proposal["parent"] in ("original", prev)
            text="<think>\n\n</think>\n\n"+proposal["text"].strip()
            request(t,tag,text,proposal=proposal)

def make_feedback():
    for t in read(RUN/"selection.json")["tokens"]:
        for arm in ("free","guided"):
            tag=arm+"1"; path=RUN/"jobs"/t/tag
            if not (path/"score.json").is_file():continue
            scores=read(path/"score.json"); pred=read(path/"inference.json")
            rows={}
            for seed in map(str,SEEDS):
                s=scores['runs'][seed]
                rows[seed]={k:s[k] for k in ('metrics','simulated_events','simulated_poses')}
                rows[seed]['submitted_trajectory']=pred["runs"][seed]['submitted_trajectory']
            message={"token":t,"arm":arm,"round1":read(path/"request.json")["text"],"result":rows}
            if arm=="guided":
                for seed,v in detail(t,tag)["rows"].items():
                    message["result"][seed]["continuous_feedback"]=v
            write(PHASE/"arms"/t/f"{tag}-feedback.json",message)

if __name__=="__main__":
    import sys
    action=sys.argv[1]
    if action=="select":select()
    elif action=="feedback":make_feedback()
    else:register(int(action))
