"""Extend the fixed Qwen HUG menu with two unmodified Alpamayo 1.5 candidates."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from data import INPUT, OUTPUT, PACKAGE, read, save, sha


PILOT=PACKAGE.parent/"1130-idea-pilot"
SRC=PILOT/"src"
HUG=PACKAGE/"inputs/hug"
BOARD=HUG/"roster.json"
XIN=INPUT/"cross-hug"
XOUT=OUTPUT/"cross-hug"
MANIFEST=XIN/"roster.json"
OLD=PILOT/"inputs/world-motion-alpa15"
RAW=PILOT/"inputs/world-motion/manifest.json"
sys.path[:0]=[str(PACKAGE/"src"),str(SRC)]


def encoded(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def freeze():
    parent=read(BOARD)
    old=read(OLD/"manifest.json")["cases"]
    old_by_id={row["id"]:row for row in old}
    old_groups={row["group"] for row in old}
    source={r["id"]:r for r in read(RAW)["cases"]}
    rows=[]
    for item in parent["rows"]:
        ident=item["id"]
        case=source[ident]
        entry={k:item[k] for k in ("id","group","split","dataset","factual_history","frames_sha256","render_sha256","initial_speed")}
        entry["input_sha256"]=encoded(case)
        entry["old_1p5_group"]=item["group"] in old_groups
        entry["old_supplement"]=ident in old_by_id
        if ident in old_by_id:
            assert old_by_id[ident]["input_sha256"]==entry["input_sha256"]
        for kind in ("text","action"):
            entry[kind+"_seeds"]=[int(encoded(["cross-hug-1201-v1",ident,kind,i])[:8],16) for i in (0,1)]
        rows.append(entry)
    save(MANIFEST,{"source_roster_sha256":sha(BOARD),"source_cases_sha256":sha(RAW),
         "protocol_sha256":sha(PACKAGE/"notes/interface-nuscenes-cross-freeze.md"),
         "existing_1p5_roster_sha256":sha(OLD/"manifest.json"),"rows":rows})
    print("Frozen",len(rows),"supplements already available",sum(r["old_supplement"] for r in rows))


def supplements(row):
    return OLD/"supplement" if row["old_supplement"] else XIN/"supplement"


def image_input(row,case):
    import alpa15_motion_inputs as bridge
    from alpa15_motion_infer import build_native_input
    with patch.object(bridge,"SUPPLEMENT",supplements(row)):
        mapped,proof=bridge.load_case(row,case)
    factual=row["factual_history"]
    inputs=[build_native_input(case,mapped[factual],proof,seed,factual) for seed in row["text_seeds"]]
    # The frozen Qwen actor maps HUGSIM codes to right, left, straight in this
    # order. Compare against the independently serialized Alpamayo nav text.
    expected=("Turn right","Turn left","Continue straight")[int(case["ego_states_prefix"][-1]["command"])]
    assert inputs[0].navigation.instruction_text==expected
    return inputs,proof


def render(rows,raw,rank):
    import alpa15_motion_render as render_utils
    from alpa15_motion_inputs import inspect_source
    from world_motion_inputs import normalize
    from hug_truth import configure
    core=None
    for row in rows:
        ident=row["id"]
        final=supplements(row)/ident
        if (final/"RENDER.json").is_file():
            continue
        if row["old_supplement"]:
            raise FileNotFoundError(f"Expected existing supplemented source for {ident}")
        if core is None:
            core=configure(rank)
        source=inspect_source(raw[ident])
        assert source["state"]=="source_ready"
        final.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=final.parent,prefix=".render-") as stage:
            directory=Path(stage)/"verified"
            directory.mkdir()
            with patch.object(render_utils,"PILOT",XOUT),patch.object(render_utils,"PANEL",MANIFEST):
                receipt=render_utils.render_one(core,row,normalize(raw[ident]),source,directory)
            save(directory/"RENDER.json",receipt)
            directory.rename(final)


def infer(rows,raw,cpu):
    import torch
    import alpa15_motion_infer as driver
    model=None
    for row in rows:
        ident=row["id"]
        out=XOUT/("cpu" if cpu else "actions")/(ident+".json")
        if out.exists():
            result=read(out)
            assert result["manifest_sha256"]==sha(MANIFEST) and result["code_sha256"]==sha(Path(__file__))
            continue
        inputs,proof=image_input(row,raw[ident])
        result={"manifest_sha256":sha(MANIFEST),"code_sha256":sha(Path(__file__)),"id":ident,
            "group":row["group"],"world":row["factual_history"],"evidence":proof,
            "nav":inputs[0].navigation.instruction_text,"driver":driver.identity()}
        if cpu:
            from alpasim_driver.models.alpamayo_base import build_ego_history
            xyz,rotation,_=build_ego_history(inputs[0].ego_pose_history,inputs[0].navigation.timestamp_us)
            result.update(image_counts={name:len(frames) for name,frames in inputs[0].camera_images.items()},
                          xyz_shape=list(xyz.shape),rotation_shape=list(rotation.shape))
        else:
            if not torch.cuda.device_count()==1:
                raise RuntimeError("Alpamayo worker requires one assigned accelerator")
            if model is None:
                model=driver.native.load_model("1.5")
            actions=[]
            for i,request in enumerate(inputs):
                prediction=driver.task_inputs(model,request,row["action_seeds"][i])
                assert np.array_equal(prediction["native_relative_times_us"],np.arange(1,65)*100000)
                assert prediction["expert_noise"]["seed"]==row["action_seeds"][i]
                actions.append(prediction)
            result["actions"]=actions
        save(out,result)
        print("CPU" if cpu else "Decoded",ident,flush=True)


def evaluate(rows,rank):
    from hug_truth import NativeOracle,configure,full_geometry,route_public,world_tracks
    from hug_board import displacements,WORLDS
    from world_pair_physics import controls_for_native,rollout_ego
    core=None
    for row in rows:
        ident=row["id"]
        action_file=XOUT/"actions"/(ident+".json")
        physical_file=HUG/"physical"/(ident+".json")
        dest=XOUT/"six-world"/(ident+".json")
        binding={"manifest_sha256":sha(MANIFEST),"raw_actions_sha256":sha(action_file),
                 "physical_sha256":sha(physical_file),"evaluation_code_sha256":sha(Path(__file__)),
                 "oracle_code_sha256":sha(PACKAGE/"src/hug_truth.py")}
        if dest.exists():
            assert read(dest)["binding"]==binding
            continue
        case=read(physical_file)
        current=case["ego_states_prefix"][-1]
        box=current["ego_box"]
        start=np.asarray([*box[:2],box[6],current["ego_velo"],case["steering"]])
        outputs=read(action_file)["actions"]
        ctrl=np.stack([controls_for_native(np.asarray(r["native_trajectory_forward_left_yaw"][:50],dtype=np.float32),
                                         start,4.0) for r in outputs])
        tracks=np.stack([rollout_ego(start,u) for u in ctrl])
        actors=world_tracks(case,displacements(row["initial_speed"]))
        spec,_,_=route_public(case,tracks)
        white=full_geometry(spec,tracks,actors)
        if core is None:
            core=configure(rank)
        oracle=NativeOracle(core,case,ctrl,tracks,actors,XOUT/"runtime"/"score"/ident)
        try:
            events=[[oracle.run(w,a) for a in range(2)] for w in range(len(WORLDS))]
        finally:
            oracle.close()
        labels=[[q["bit"] for q in world] for world in events]
        save(dest,{"binding":binding,"id":ident,"group":row["group"],"worlds":list(WORLDS),
             "raw_names":["alpa15_0","alpa15_1"],"values":labels,"events":events,"controls":ctrl.tolist(),
             "ego_shapes":list(tracks.shape),"whitebox":white,
             "all_white_match":np.array_equal(white["labels"],labels)})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","render","preflight","infer","evaluate"))
    p.add_argument("--split",choices=("development","confirmation"),default="development")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--id")
    args=p.parse_args()
    if args.stage=="freeze":
        freeze()
    else:
        raw={r["id"]:r for r in read(RAW)["cases"]}
        pack=read(MANIFEST)
        assert pack["source_roster_sha256"]==sha(BOARD) and pack["source_cases_sha256"]==sha(RAW)
        selected=[r for r in pack["rows"] if r["split"]==args.split and (not args.id or args.id==r["id"])]
        if not 0<=args.rank<args.shards or (args.id and not selected):
            raise ValueError("Invalid worker or case")
        selected=selected[args.rank::args.shards]
        if args.stage=="render":render(selected,raw,args.rank)
        elif args.stage=="evaluate":evaluate(selected,args.rank)
        else:infer(selected,raw,args.stage=="preflight")
