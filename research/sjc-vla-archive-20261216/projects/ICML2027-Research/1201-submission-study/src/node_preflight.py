"""Verify the real Pod identity, live devices and research mounts before pool admission."""
import json
import os
from pathlib import Path
import sys
from dlc_scope import identity
from study_common import TASK,digest,save


if __name__=="__main__":
    import torch
    jid,host=identity()
    if jid!=sys.argv[1]:raise ValueError("Selected Pod and cloud JobId differ")
    paths={"roster":TASK/"inputs/hug/roster.json","qwen":Path("/mnt/workspace/Qwen-Drive/weights/Qwen-Drive-1.0-4B/manifest.json"),
           "nuplan":Path("/mnt/data/nuplan-full"),"nusc":Path("/mnt/data/nuscene/v1.0-trainval/scene.json"),
           "team_weights":Path("/mnt/LLM_weight"),"hugsim":Path("/mnt/data/hugsim/scenes"),
           "python":Path("/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration/work/env/bin/python"),
           "smart":TASK/"env/smart-inputs/nuplan-smart.ckpt"}
    readable={k:os.access(p,os.R_OK) for k,p in paths.items()}
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    rec={"id":jid,"host":host,"actual_devices":devices,"count":len(devices),"readable":readable,
         "torch":torch.__version__,"cuda_abi":torch.version.cuda,"roster_sha256":digest(paths["roster"])}
    save(TASK/"monitor"/("native-node-"+jid+".json"),rec)
    print(json.dumps(rec),flush=True)
    if len(devices)!=16 or not all(readable.values()):raise RuntimeError("Missing mounted input or incomplete card set")
