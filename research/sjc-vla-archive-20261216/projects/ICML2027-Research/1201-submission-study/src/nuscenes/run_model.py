"""Use the frozen native Qwen menu on nuScenes, with explicit raw-input receipts."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

from data import INPUT, OUTPUT, PACKAGE, VIEWS, read, save, sha


def main(args):
    sys.path.insert(0,str(PACKAGE/"src/native"))
    from infer_qwen import cpu_check, gpu_infer
    from qwen_runtime import QwenPilot
    from policy import CAMERA_VIEWS, driving_scene

    manifest = INPUT / (args.split+"-visual.json")
    cases = read(manifest)["cases"]
    if not 0 <= args.rank < args.world_size:
        raise ValueError("Invalid rank")
    selected = cases[args.rank::args.world_size]
    dest = OUTPUT / (args.split+"-"+args.stage)
    dest.mkdir(parents=True,exist_ok=True)
    if not selected:
        save(dest/f"rank-{args.rank}.json",{"cases":[],"manifest_sha256":sha(manifest)})
        return
    model = QwenPilot("both") if args.stage=="infer" else None
    receipts=[]
    for case in selected:
        paths={}
        for camera,view in zip(VIEWS,CAMERA_VIEWS,strict=True):
            exposures=case["images"][camera]
            for item in exposures:
                if not 0<=item["slot_us"]-item["exposure_us"]<=125000 or sha(Path(item["local_path"]))!=item["sha256"]:
                    raise ValueError(f"Invalid image receipt for {case['token']}")
            paths[view]=[s["local_path"] for s in exposures]
        h=case["ego"]
        scene=driving_scene(paths,np.array(h["history"]),np.array(h["velocity"]),np.array(h["acceleration"]),
                            case["route"]["command"],token=case["token"])
        obs={"recording":case["recording"],"scene":case["scene"],"route":case["route"],
             "camera_source":"nuScenes real 12Hz sample/sweep exposures",
             "camera_exposure_us":{k:[x["exposure_us"] for x in v] for k,v in case["images"].items()},
             "history_source":"official 50Hz CAN ego pose, local xy, body velocity/acceleration",
             "input_only_keys":sorted(case.keys())}
        target=dest/(case["token"]+".json")
        if target.exists():
            current=read(target)
            assert current["manifest_sha256"]==sha(manifest) and current["runner_sha256"]==sha(Path(__file__))
        else:
            result=(cpu_check(case,scene,obs) if model is None else gpu_infer(case,scene,obs,model,args.parity))
            save(target, result|{"manifest_sha256":sha(manifest),"runner_sha256":sha(Path(__file__)),
                                 "native_inference_code_sha256":sha(PACKAGE/"src/native/infer_qwen.py"),
                                 "stage":args.stage,"protocol":"nuscenes-native-input-v1"})
        receipts.append({"token":case["token"],"sha256":sha(target)})
    save(dest/f"rank-{args.rank}.json",{"cases":receipts,"manifest_sha256":sha(manifest)})
    print(args.stage,args.split,len(receipts),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("preflight","infer"))
    parser.add_argument("--split",choices=("smoke","development","confirmation"),default="smoke")
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--world-size",type=int,default=1)
    parser.add_argument("--parity",action="store_true")
    main(parser.parse_args())
