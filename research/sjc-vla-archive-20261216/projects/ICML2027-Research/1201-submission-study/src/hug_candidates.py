"""Decode an unmodified eight-proposal Qwen menu from a single real sensor history."""
import argparse
import sys
from time import monotonic
import zipfile

import numpy as np

from study_common import PILOT,TASK,arrays,digest,load,save
from hug_board import BOARD,DIRECTORY,SOURCE,WORLDS,displacements,select

sys.path.append(str(PILOT/"src"))


def generate(rows):
    from qwen_runtime import PreparedScene,QwenPilot,identity,input_signature,torch
    from hugsim_actor import History
    from world_view_qwen import make_scene,validate_exposures
    cases={c["id"]:c for c in load(SOURCE/"manifest.json")["cases"]}
    weights=identity()
    policy=None
    for r in rows:
        ident=r["id"]
        dest=DIRECTORY/"candidates"/(ident+".json")
        if dest.exists():
            old=load(dest)
            if old["roster_sha256"]!=digest(BOARD) or old["inference_code_sha256"]!=digest(__file__) or len(old["actions"])!=8:
                raise ValueError(f"Invalid earlier inference: {ident}")
            continue
        if torch.cuda.device_count()!=1:
            raise ValueError("One explicitly selected DSW or DLC device is required per worker")
        if policy is None:policy=QwenPilot("both")
        t=monotonic()
        case=cases[ident]
        directory=SOURCE/"rendered"/ident
        frames=directory/"frames.zip"
        assert digest(frames)==r["frames_sha256"] and digest(directory/"RENDER.json")==r["render_sha256"]
        with zipfile.ZipFile(frames) as archive:
            times=validate_exposures(case,archive,load(directory/"RENDER.json"),("slow","fast"))
            scene,_=make_scene(case,archive,r["factual_history"],History,times)
        encoded=policy.model.processor(scene,with_reasoning=True,device="cpu")
        phash=input_signature(encoded)
        gpu={k:v.to(policy.model.device) if torch.is_tensor(v) else v for k,v in encoded.items()}
        prepared=PreparedScene(gpu,{},phash)
        turns=[];actions=[]
        for c,mode in enumerate(("greedy","sampled")):
            seeds=r["action_seeds"][c]
            kw={"text_seed":r["text_seed"],"temperature":.7,"top_p":.95} if mode=="sampled" else {}
            turn=policy.generate(prepared,**kw)
            turns.append(turn.receipt)
            noise=policy.sample_noise(seeds)
            for head in ("rl","il"):
                ret=policy.plan_batch(prepared,turn,seeds,head=head,noise=noise.clone())
                for j,item in enumerate(ret):
                    traj=np.asarray(item["native_trajectory"],dtype=np.float32)
                    assert traj.shape==(50,3) and np.isfinite(traj).all()
                    actions.append({"name":f"{head}_{mode}_{j}","seed":item["action_seed"],
                                    "noise_sha256":item["expert_noise_sha256"],"native":traj.tolist()})
        torch.cuda.synchronize()
        save(dest,{"id":ident,"group":r["group"],"split":r["split"],"factual_history":r["factual_history"],
                   "input_sha256":phash,"frames_sha256":r["frames_sha256"],"weights":weights,"turns":turns,"actions":actions,
                   "roster_sha256":digest(BOARD),"inference_code_sha256":digest(__file__),"wall_seconds":monotonic()-t})
        print(ident,"8 raw plans",round(monotonic()-t,2),flush=True)


def prepare(rows):
    from native_il_action_menu import localize
    from world_pair_physics import controls_for_native,rollout_ego
    for r in rows:
        dest=DIRECTORY/"controls"/(r["id"]+".npz")
        receipt=dest.with_suffix(".json")
        raw_path=DIRECTORY/"candidates"/(r["id"]+".json")
        physical=DIRECTORY/"physical"/(r["id"]+".json")
        if receipt.exists():
            old=load(receipt)
            assert digest(raw_path)==old["candidates_sha256"] and digest(dest)==old["controls_sha256"]
            continue
        raw=load(raw_path)
        c=load(physical)
        current=c["ego_states_prefix"][-1]
        box=current["ego_box"]
        ego=np.asarray([*box[:2],box[6],current["ego_velo"],c["steering"]])
        controls=np.stack([controls_for_native(np.asarray(a["native"],dtype=np.float32),ego,4.) for a in raw["actions"]])
        tracks=np.stack([rollout_ego(ego,u) for u in controls])
        paths=np.stack([localize(x,ego) for x in tracks])
        disp=displacements(r["initial_speed"])
        assert (controls.shape,paths.shape,disp.shape)==((8,16,2),(8,17,3),(6,17))
        assert np.isfinite(controls).all() and np.isfinite(paths).all()
        canon=[]
        for i,u in enumerate(controls):
            j=next((j for j in range(i) if np.array_equal(controls[j],u)),i)
            canon.append(j)
        arrays(dest,names=[a["name"] for a in raw["actions"]],controls=controls,world_poses=tracks,
               local_xy_yaw=paths,world_names=WORLDS,displacement=disp,representative=canon)
        save(receipt,{"id":r["id"],"candidates_sha256":digest(raw_path),"physical_sha256":digest(physical),
                     "controls_sha256":digest(dest),"unique_controls":len(set(canon)),"preparation_code_sha256":digest(__file__)},immutable=True)
        print(r["id"],"unique controls",len(set(canon)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("generate","prepare"))
    p.add_argument("--split",choices=("development","confirmation","all"),default="development")
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    rows=select(args.split,args.rank,args.shards,args.limit)
    generate(rows) if args.stage=="generate" else prepare(rows)
