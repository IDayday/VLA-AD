"""Score the added actual recorded recovery on every same natural observation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

from anchor_explore import TASK, read, unchanged
from bc_expand import array, atomic_file, bind, mapper
from offset_recovery_fourth_actor import BANK, recovery_actor
from offset_selector_pack import EXTERNAL, certified, natural
from offset_selector_train import ROLES, ROOT as PRIOR

ROOT=TASK/"runtime/edge-target-explore/navhard-offset-recovery-four"
PLAN=TASK/"research/edge-navhard-recovery-fourth-selector.md"
LOCK=ROOT/"frozen.json"
SOURCE=TASK/"src/edge_recovery/source_program.py"
CHECKPOINT=TASK/"runtime/edge-source-recovery/policies/recorded-recovery-mean/policy.json"


def register():
    a,b=bind(SOURCE),bind(CHECKPOINT)
    if (a["sha256"],b["sha256"])!=("a1e1179e312fd851c3d2d980925b04188d2a52dbbae52a69e73b6747db09bee6",
                                   "d550926e3bff4b4a83345b5325eb60a35aaa62cf7e08557075778f9a361552e5"):
        raise ValueError("The fourth candidate requires the original exact released recovery actor")
    first=read(PRIOR/"first/frozen.json")
    ROOT.mkdir(parents=True,exist_ok=True)
    value={"bank":list(BANK),"committee":first["committee"],"committee_program":first["committee_program"],
           "recovery":{"actor":a,"checkpoint":b},"plan":bind(PLAN),
           "native_same_three_first_experiment":bind(PRIOR/"first/source-accepted.json"),
           "shifted_roster":bind(EXTERNAL/"expanded/early-roster.json"),"source_budget_fixed":True}
    unchanged(LOCK,value)
    return value


@torch.inference_mode()
def predict_rows(rows):
    torch.set_num_threads(1)
    m=mapper("TRAIN")
    h=array("TRAIN","aux")
    actor=recovery_actor(read(LOCK)["recovery"])
    outputs=[]
    for i in range(0,len(rows),24):
        loc=rows[i:i+24]
        x=m.gather(loc)
        obs,query,aux=x["z"],x["query"],torch.from_numpy(h[loc])
        outputs.extend(actor(obs[j:j+1],query[j:j+1],aux[j:j+1]).numpy()[0] for j in range(len(loc)))
    return np.stack(outputs)


def capture(role,smoke=False):
    lock=register()
    source,origin=natural(role)
    m=mapper("TRAIN")
    focus=6 if smoke else len(source["natural_tokens"])
    labels=source["natural_tokens"][:focus]
    locations={str(k):j for j,k in enumerate(m.tokens)}
    indices=np.asarray([locations[k] for k in labels])
    order=np.argsort(m.coordinates[indices,0])
    if smoke:
        absolute=predict_rows(indices)
        folder=ROOT/"engineering"
    else:
        parts=[p for p in np.array_split(order,9) if len(p)]
        with ProcessPoolExecutor(max_workers=len(parts),mp_context=multiprocessing.get_context("spawn")) as workers:
            absolute=np.concatenate(list(workers.map(predict_rows,[indices[p] for p in parts])))[np.argsort(order)]
        folder=ROOT/role
    if absolute.shape!=(len(indices),8,3) or not np.isfinite(absolute).all():
        raise ValueError("The fourth exact actor omitted a true natural observation")
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/"natural-fourth-command.npz"
    atomic_file(file,lambda f:np.savez(f,tokens=labels,poses=absolute[:,None],candidate_ids=np.zeros((len(labels),1),dtype=np.int64)))
    unchanged(folder/"natural-fourth-forecast.json",{"signed_study":bind(LOCK),"forecast":bind(file),"ordinary_source":origin,
              "causal_board":m.plan_sha,"rows":len(labels),"exact_actor":lock["recovery"],"engineering_only":smoke})
    print(role,len(labels),folder,flush=True)


def score(root):
    saved=read(root/"natural-fourth-forecast.json")
    file=certified(saved["forecast"])
    with np.load(file,allow_pickle=False) as f:
        tokens,commands=f["tokens"],f["poses"]
    workers = min(12, len(os.sched_getaffinity(0)), len(tokens))
    v1=root/"v1"
    if not v1.exists():
        with TemporaryDirectory(dir=root) as temporary:
            target=Path(temporary)/"logged"
            subprocess.run([sys.executable,"-Bu","src/score_candidates.py","--protocol","v1","--split","TRAIN","--input",str(file),
                            "--workers",str(workers),"--batch-size","1","--verify-per-scene","1","--output",str(target)],cwd=TASK,check=True)
            target.rename(v1)
    logged=read(v1/"complete.json")
    if (logged["scenes"]!=len(tokens) or logged["verified"]!=len(tokens) or logged["input_sha256"]!=digest_for(file)
            or not np.array_equal(np.load(v1/"tokens.npy",allow_pickle=False),tokens)):
        raise ValueError("Source native v1 used a different issued fourth action")
    scores=np.load(v1/"metrics.npy",allow_pickle=False)[:,0,logged["metric_names"].index("score")]*100
    reactive=root/"native-fourth-idm.json"
    if not reactive.exists():
        subprocess.run([sys.executable,"-Bu","src/edge_target_explore/offset_recovery_fourth_idm.py",str(root)],cwd=TASK,check=True)
    response=read(reactive)
    with np.load(certified(response["labels"]),allow_pickle=False) as outcomes:
        if response["commands"]!=bind(file) or not np.array_equal(outcomes["tokens"],tokens):
            raise ValueError("The source IDM environment did not score these exact commands")
        react=outcomes["idm"]
    failed=response["actual_original_log_route_key_errors"]
    output=root/"natural-fourth-action-scores.npz"
    atomic_file(output,lambda f:np.savez(f,tokens=tokens,v1=scores,idm=react,issued=commands[:,0]))
    unchanged(root/"natural-fourth-scored.json",{"actual":bind(file),"rows":len(tokens),"filled_IDM":int(np.isfinite(react).sum()),
              "raw_IDM_route_rejections":failed,"v1":bind(v1/"complete.json"),"reactive":bind(reactive),"scores":bind(output),
              "same_native_candidate_singletons_checked":int(logged["verified"])})
    print(root,len(tokens),float(scores.mean()),float(np.nanmean(react)),len(failed),flush=True)


def digest_for(path):
    return bind(path)["sha256"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","smoke","capture","score"))
    p.add_argument("--role",choices=ROLES)
    a=p.parse_args()
    if a.phase=="prepare":
        register()
    elif a.phase=="smoke":
        capture("fit",smoke=True)
        score(ROOT/"engineering")
    elif a.phase=="capture":
        capture(a.role)
    else:
        score(ROOT/a.role)
