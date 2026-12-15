"""Score the same independently eligible four-command deployment in v2 and Waymo."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from anchor_explore import TASK,read,unchanged,validated_score
from bc_expand import bind
from offset_recovery_fourth_target import HOME, LOCK

PLUGIN=Path(__file__).with_name("offset_recovery_fourth_inference.py")
DROP=HOME/"qualified-A"


def register():
    science=read(HOME/"accepted.json")
    choice=science["selected_for_A"]
    if choice is None:
        raise ValueError("A single four-command policy must reach both complete official thresholds")
    recorded=science["candidates"][choice]
    which=read(HOME/"TEST/exports.json")["aliases"][choice]
    forecast=read(HOME/"TEST/exports.json")["unique"][which]
    if ((recorded["v1"]["value"]<94 or recorded["navhard"]["scores"]["value"]<45)
            or bind(TASK/forecast["path"])!=forecast or recorded["v1"]["forecast_sha256"]!=forecast["sha256"]):
        raise ValueError("The exact tested v1 and ND roles do not support the same actor")
    same=read(LOCK)["same_source_confirmed_actors"][choice]
    if same!=bind(TASK/same["path"]):
        raise ValueError("The source-trained exact target actor changed after native scoring")
    unchanged(DROP/"frozen.json",{"chosen_global_actor":choice,"native_results":bind(HOME/"accepted.json"),
              "prediction":forecast,"actor":bind(PLUGIN),"weights":same,"paired_target":bind(HOME/"fixed-paired.json")})
    return read(DROP/"frozen.json")


def v2():
    contract=register()
    name=contract["chosen_global_actor"]
    result=DROP/"v2"
    if not result.exists():
        with TemporaryDirectory(dir=DROP) as tmp:
            native=Path(tmp)/"verified"
            subprocess.run([sys.executable,"-Bu","src/score_policies.py","--split","TEST","--protocol","v2",
                            "--workers","16","--verify-scenes","16","--output",str(native),"--predictions",
                            f"{name}={TASK/contract['prediction']['path']}"],cwd=TASK,check=True)
            native.rename(result)
    confirmed=validated_score(result/"complete.json",name,contract["prediction"]["sha256"],"v2")
    if confirmed["valid_EC"]!=10040:
        raise ValueError("Official v2 extended comfort lost true paired contexts")
    unchanged(DROP/"v2-accepted.json",{"original_both_A_thresholds":bind(DROP/"frozen.json"),"score":confirmed})


def waymo():
    cfg=register()
    stage="four-command-A-"+cfg["chosen_global_actor"]
    model=cfg["weights"]
    args=["--weights",str(TASK/model["path"]),"--program",str(PLUGIN),
          "--proof",str(DROP/"frozen.json"),"--weight-sha",model["sha256"]]
    for action,opts in (("freeze",args),("infer",[]),("score",[])):
        subprocess.run(["bash","src/edge_waymo/run_extension.sh",action,stage,*opts],cwd=TASK,check=True)
    formal=TASK/"runtime/edge-waymo/extensions/heads"/stage/"dlc/accepted.json"
    values=read(formal)["results"]["paired"]
    if values["count"]!=479:
        raise ValueError("All official Waymo observed frames are required")
    unchanged(DROP/"waymo-accepted.json",{"original_both_A_thresholds":bind(DROP/"frozen.json"),"native":bind(formal),
                                       "RFS_479":values["rfs_overall"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","v2","wod"))
    {"freeze":register,"v2":v2,"wod":waymo}[p.parse_args().phase]()
