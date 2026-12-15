"""Bind the first exact v1-qualified human-reference actor and score its matched transfers."""

import argparse
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import TASK,digest,read,unchanged,validated_score
from bc_expand import bind
from human_same_anchor_inference import load_policy
from human_same_anchor_study import LOCK,NUMERIC,ROOT

NODE="dlch36bkb1sl1c3u"
PLUGIN=Path(__file__).with_name("human_same_anchor_inference.py")
TRANSFER=ROOT/"selected-transfer"


def prepare():
    files=[p for p in (ROOT/"v1-accepted.json",ROOT/"extra-v1-accepted.json") if p.is_file()]
    selected=next((p for p in files if read(p)["eligible"]),None)
    if selected is None:
        raise ValueError("No exact verified same-BC v1 policy has yet cleared 94")
    score=read(selected)
    short=score["first_nomination_solely_by_complete_native_v1"]
    phase="initial" if selected.name=="v1-accepted.json" else "extra"
    home=ROOT/phase/"TEST"
    name="human-six-"+short
    weights=ROOT/"policies"/(short+".json")
    entry=TASK/"runtime/edge-evening/policies"/name/"hug-entry.json"
    forecast=read(home/"exports.json")["forecasts"][short]
    if (score["tested"][short]["value"]<94 or score["tested"][short]["forecast_sha256"]!=forecast["sha256"]
            or bind(TASK/forecast["path"])!=forecast or read(weights)["frozen"]!=bind(LOCK)):
        raise ValueError("Same exact A native qualification required")
    unchanged(entry,{"kind":"custom","method":name,"weights":str(weights),"weights_sha256":digest(weights),
              "plugin":str(PLUGIN),"plugin_sha256":digest(PLUGIN)})
    authority={"arm":name,"name":short,"phase":phase,"weights":bind(weights),"actor":bind(PLUGIN),
               "qualification":bind(selected),"NAVTEST_v1":score["tested"][short],"forecast":forecast,"shared_numeric_assets":bind(NUMERIC),
               "HUG_exact_live_entry":bind(entry),"single_configuration_nominated_by_NAVTEST_v1":True}
    unchanged(TRANSFER/"frozen.json",authority)
    return authority


def live_model(name):
    lock=prepare()
    if lock["arm"]!=name:
        raise ValueError("Only the one previously qualified v1 A is eligible")
    return name,TASK/lock["weights"]["path"]


def v2():
    lock=prepare()
    outcome=TRANSFER/"v2"
    name=lock["name"]
    forecast=TASK/lock["forecast"]["path"]
    if not outcome.exists():
        with TemporaryDirectory(dir=TRANSFER) as temp:
            stage=Path(temp)/"native"
            subprocess.run([sys.executable,"-Bu","src/score_policies.py","--protocol","v2","--split","TEST",
                            "--workers","16","--verify-scenes","16","--output",str(stage),
                            "--predictions",f"{name}={forecast}"],cwd=TASK,check=True)
            stage.rename(outcome)
    accepted=validated_score(outcome/"complete.json",name,lock["forecast"]["sha256"],"v2")
    if accepted["valid_EC"]!=10040:
        raise ValueError("The verified same person-ref actor requires full native comfort coverage")
    unchanged(TRANSFER/"v2-accepted.json",{"score":accepted,"frozen":bind(TRANSFER/"frozen.json")})


def wod():
    lock=prepare()
    stage=lock["arm"]
    inputs=["--weights",str(TASK/lock["weights"]["path"]),"--program",str(PLUGIN),
            "--proof",str(TRANSFER/"frozen.json"),"--weight-sha",lock["weights"]["sha256"]]
    for phase,choices in (("freeze",inputs),("infer",[]),("score",[])):
        subprocess.run(["bash","src/edge_waymo/run_extension.sh",phase,stage,*choices],cwd=TASK,check=True)
    official=TASK/"runtime/edge-waymo/extensions/heads"/stage/"dlc/accepted.json"
    score=read(official)["results"]["paired"]
    if score["count"]!=479:
        raise ValueError("Mapped Waymo score rows must cover all exactly rated observations")
    unchanged(TRANSFER/"waymo-accepted.json",{"frozen":bind(TRANSFER/"frozen.json"),"native":bind(official),
                                           "RFS_479":score["rfs_overall"],"Spotlight":score.get("rfs_spotlight")})


def validate_actor():
    lock=prepare()
    actual=read(TASK/lock["forecast"]["path"])
    torch.set_num_threads(1)
    declared=load_policy(TASK/lock["weights"]["path"])
    fixture=TASK/"delivery/edge-g2-94-92/example-features.npz"
    with np.load(fixture,allow_pickle=False) as data:
        keys=data["tokens"].tolist()
        z,q,h=[torch.from_numpy(data[k]) for k in ("z","query","aux")]
        with torch.inference_mode():
            for i,token in enumerate(keys):
                output=declared(z[i:i+1],q[i:i+1],h[i:i+1]).numpy()[0]
                if not np.array_equal(output.view(np.uint32),np.asarray(actual[token],np.float32).view(np.uint32)):
                    raise ValueError("Shared human VLA actor changed a qualified NAVTEST complete command")
    head=lock["arm"]
    unchanged(TRANSFER/"hug-proofs"/(head+".json"),{"checkpoint":lock["weights"]["sha256"],"actor":digest(PLUGIN),
                 "frozen_NAV_pred":lock["forecast"],"observed_inputs_bitwise":len(keys)})
    return lock


def hug(phase):
    locked=validate_actor()
    if phase=="full" and not socket.gethostname().startswith(NODE+"-"):
        raise ValueError("Use the already authorized h36 native full HUG allocation")
    ready=TRANSFER/"hug-authority.json"
    unchanged(ready,{"full_nomination":locked["arm"],"same_actor_as_NAVTEST":True,"frozen":bind(TRANSFER/"frozen.json")})
    with (patch.object(anchor_hug,"ROOT",TRANSFER),patch.object(anchor_hug,"model",live_model),
          patch.object(anchor_hug,"ACTOR",PLUGIN),patch.object(anchor_hug,"SELECTION",ready)):
        anchor_hug.launch(locked["arm"],phase)


def navhard(mode):
    lock=prepare()
    controls=read(ROOT/("v1-accepted.json" if lock["phase"]=="initial" else "extra-v1-accepted.json"))
    choices=[lock["name"]] if mode=="top" else [x for x in controls["eligible"] if x!=lock["name"]]
    loc=ROOT/lock["phase"]/"NAVHARD"
    forecasts=read(loc/"exports.json")
    output=loc/("navhard-"+mode)
    if not choices:
        unchanged(loc/"no-remaining-eligible.json",{"first":lock["name"],"all_complete_v1_qualified":controls["eligible"]})
        return
    if output.exists():
        return
    with TemporaryDirectory(dir=loc) as temp:
        native=Path(temp)/"generated"
        cmd=[sys.executable,"-Bu","src/score_policies.py","--protocol","navhard","--split","NAVHARD","--workers","17",
             "--verify-scenes","16","--output",str(native)]
        for name in choices:
            actual=forecasts["forecasts"][name]
            if bind(TASK/actual["path"])!=actual:
                raise ValueError("Matched exact candidate NavHard signatures changed")
            cmd+=["--predictions",f"{name}={TASK/actual['path']}"]
        subprocess.run(cmd,cwd=TASK,check=True)
        native.rename(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","validate","v2","wod","hug-smoke","hug-full","navhard-top","navhard-rest"))
    phase=parser.parse_args().phase
    if phase.startswith("hug-"):
        hug(phase[4:])
    elif phase.startswith("navhard-"):
        navhard(phase[8:])
    else:
        {"prepare":prepare,"validate":validate_actor,"v2":v2,"wod":wod}[phase]()
