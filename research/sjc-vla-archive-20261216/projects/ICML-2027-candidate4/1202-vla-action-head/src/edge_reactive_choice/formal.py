"""Export one frozen scene-wise policy, then bind standard NAVSIM and NavHard scoring."""

import argparse
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from choice import frozen_choices
from opportunity import bootstrap
from source_panel import ARMS, MENU, ROOT, TASK, bind, once, read, sha

sys.path.insert(0, str(TASK/"src/edge_evening"))
import official


ROWS={"TEST":12146,"NAVHARD":5912}
PROTOCOL={"TEST":("v1","v2"),"NAVHARD":("navhard",)}


def export(split):
    design=ROOT/"design.json"
    confirmation=read(ROOT/"confirm.json")
    if (confirmation["design"]!=bind(design) or
            confirmation["status"]!="C_REACTIVE_CHOICE_CONFIRMATION"):
        raise ValueError("Require the same B-selected policy on independent C")
    decision=read(design)
    if decision["source_freeze"]!=bind(ROOT/"freeze.json") or decision["fitted"]!=bind(ROOT/"models/complete.json"):
        raise ValueError("Pre-outcome source model and fitting receipt differ")
    lock=ROOT/"frozen-policy.json"
    once(lock,{"status":"REACTIVE_CHOICE_FROZEN_OFFICIAL","design":bind(design),
               "confirmation":bind(ROOT/"confirm.json"),"source":bind(ROOT/"freeze.json"),
               "head_seeds":[271171,271172,271173]})
    home=MENU/split
    signature=home/"complete.json"
    deployed=read(signature)
    reference=read(MENU/"fit/complete.json")
    commands=home/"commands.npz"
    context=home/"context.npy"
    if (sha(commands)!=deployed["commands_sha256"] or sha(context)!=deployed["context_sha256"] or
            deployed["weights"]!=reference["weights"]):
        raise ValueError("Changed frozen candidate policy on the formal split")
    with np.load(commands,allow_pickle=False) as rows:
        ids=[deployed["arms"].index(key) for key in ARMS]
        choices=rows["poses"][:,ids]
        tokens=rows["tokens"].astype(str)
    context_batch=np.load(context,mmap_mode="r",allow_pickle=False)
    if (len(tokens)!=ROWS[split] or len(set(tokens))!=ROWS[split] or
            context_batch.shape!=(ROWS[split],441) or not np.isfinite(choices).all()):
        raise ValueError("Formal split count or feature geometry differs")
    selector=frozen_choices(context_batch,choices,decision)
    loc=ROOT/"official"/split
    outputs={}
    aliases={}
    fingerprints={}
    switches={}
    row=np.arange(len(tokens))
    for label, selected in selector.items():
        motion=np.ascontiguousarray(choices[row,selected])
        digest=hashlib.sha256(motion.tobytes()).hexdigest()
        if digest not in fingerprints:
            fingerprints[digest]=label
            f=loc/f"{label}.json"
            once(f,dict(zip(tokens,motion.tolist(),strict=True)))
            outputs[label]=sha(f)
        aliases[label]=fingerprints[digest]
        switches[label]=int((selected!=0).sum())
    once(loc/"exports.json",{"status":"B_FROZEN_SAME_TRAJECTORIES","bound":sha(lock),
                            "rows":ROWS[split],"source":bind(signature),"files":outputs,
                            "aliases":aliases,"changed_from_drivor_mean":switches})
    print(split,"accepted common trajectories",len(tokens),len(outputs),"physical predictions",flush=True)


def score(split, protocol):
    if protocol not in PROTOCOL[split]:
        raise ValueError("Use the original protocol for the target split")
    official.ROOT=ROOT
    native_run=official.subprocess.run

    def bounded_run(args, **kwargs):
        command=list(args)
        if "--workers" in command:
            slot=command.index("--workers")+1
            command[slot]=str(min(int(command[slot]),24))
        return native_run(command,**kwargs)

    with patch.object(official.subprocess,"run",bounded_run):
        official.score(split,protocol)


def compare(split):
    import pandas as pd

    loc=ROOT/"official"/split
    ex=read(loc/"exports.json")
    stats={}
    for protocol in PROTOCOL[split]:
        path=loc/f"native-{protocol}"
        native=read(path/"complete.json")
        signed=read(loc/f"{protocol}-verified.json")
        if (signed["native_sha256"]!=sha(path/"complete.json") or signed["export_sha256"]!=sha(loc/"exports.json") or
                signed["rows"]!=ROWS[split] or (split=="NAVHARD" and signed["groups"]!=225)):
            raise ValueError("Unpaired native protocol result")
        realized={}
        stages={}
        one=next(iter(native["models"]))
        if split=="NAVHARD":
            cohort=official.load_cohort(official.BINDING.read_bytes(),split)
            mapping=official.load_mapping(official.HARD_MAPPING.read_bytes(),cohort,cohort)
            logs=pd.read_csv(path/one/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token").log_name.str.rsplit("_",n=2).str[0]
            groups=np.array([logs[a] for a,b in mapping])
            col=official.METRICS.index("value")
            for arm in native["models"]:
                values=100*official.official_rows(path,native,arm,set(cohort),mapping)
                realized[arm]=values[:,col]
                stages[arm]=dict(zip(official.METRICS,values.mean(0).tolist(),strict=True))
        else:
            v2=loc/"native-v2"
            ref=official.scene_scores(v2,read(v2/"complete.json"),one).sort_index()
            groups=ref.log_name.str.rsplit("_",n=2).str[0].to_numpy()
            for arm in native["models"]:
                rows=official.scene_scores(path,native,arm).sort_index()
                if not rows.index.equals(ref.index):
                    raise ValueError("Changed full NAVTEST roster")
                realized[arm]=100*rows["score"].to_numpy()
        means={k:float(realized[v].mean()) for k,v in ex["aliases"].items()}
        boot=bootstrap(groups)
        differences={}
        for left in ("learned-idm","learned-logged","learned-logged-at-idm-gate"):
            for right in ("learned-logged","learned-logged-at-idm-gate","drivor-mean","six-components","soft-S","main"):
                if left!=right:
                    differences[left+" minus "+right]=boot(realized[ex["aliases"][left]]-realized[ex["aliases"][right]])
        stats[protocol]={"rows":ROWS[split],"groups":signed["groups"],"recordings":len(np.unique(groups)),
                         "native":bind(path/"complete.json"),"means_pp":means,"paired":differences,
                         "stage_means_pp":{k:stages[v] for k,v in ex["aliases"].items()} if stages else {}}
    once(loc/"complete.json",{"status":"REACTIVE_CHOICE_OFFICIAL_PAIRED_ACCEPTED","split":split,
                              "freeze":bind(ROOT/"frozen-policy.json"),"exports":bind(loc/"exports.json"),
                              "results":stats})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("export","score","compare"))
    cli.add_argument("split",choices=ROWS)
    cli.add_argument("--protocol",choices=("v1","v2","navhard"))
    opts=cli.parse_args()
    torch.set_num_threads(1)
    if opts.phase=="export":
        export(opts.split)
    elif opts.phase=="score":
        score(opts.split,opts.protocol)
    else:
        compare(opts.split)
