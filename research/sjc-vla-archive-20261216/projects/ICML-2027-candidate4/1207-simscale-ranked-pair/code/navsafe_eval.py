"""Run the ranked-pair actors on the original team PPU NavSafe-∞ roster."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from source import HOME, ORIGINAL, read, write

sys.path.insert(0,str(ORIGINAL/"src/edge_external"))
import navsafe_runner as baseline
import navsafe_balanced as balanced
from alpa import attach, few_arguments, identities

os.environ.setdefault("C4_SCALE_ALPA_MODE","synthetic")
ROOT=HOME/"runtime/edge-external/navsafe"/os.environ["C4_SCALE_ALPA_MODE"]
SCENE=HOME/"code/navsafe_scene.sh"


def prepare():
    source=read(ORIGINAL/"runtime/edge-external/navsafe/freeze.json")
    if len(source["rows"])!=280:
        raise ValueError("Use the already paired team 280-scene roster")
    source["frozen_weights"]=identities()
    source["sources_sha256"].update({str(p):baseline.sha(p) for p in
        (Path(__file__), SCENE, HOME/"code/navsafe_scene_adapter.py", HOME/"code/alpa.py", HOME/"code/action.py")})
    path=ROOT/"freeze.json"
    if path.is_file():
        if read(path)!=source:
            raise ValueError("Changed registered simulated camera or action policy")
    else:
        write(path,source)
    frozen=read(ORIGINAL/"runtime/edge-external/navsafe/balanced-schedule.json")
    frozen["phase_freeze_sha256"]=baseline.sha(path)
    write(ROOT/"schedule.json",frozen)


def invoke(command, **kwargs):
    if Path(command[0])!=baseline.HERE/"navsafe.sh":
        raise ValueError("Must run through the isolated team PPU NavSafe renderer")
    return subprocess.run([str(SCENE),*command[1:]],**kwargs)


def runner():
    baseline.ROOT=balanced.ROOT=ROOT
    balanced.FORECAST=ROOT/"schedule.json"
    baseline.ARMS=balanced.ARMS=few_arguments()
    baseline.weights=balanced.weights=identities
    baseline.subprocess=SimpleNamespace(run=invoke, STDOUT=subprocess.STDOUT)
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="balanced":
        parser=balanced.argparse.ArgumentParser()
        parser.add_argument("output")
        parser.add_argument("--shard",type=int,choices=range(8),required=True)
        args=parser.parse_args(sys.argv[2:])
        args.shards,args.arms=8,list(few_arguments())
        balanced.launch(args)
    else:
        baseline.main()


if __name__=="__main__":
    if sys.argv[1]=="actor":
        import navsafe_policy_server as server
        server.ARMS=few_arguments()
        server.G2=attach
        sys.argv[1:]=sys.argv[2:]
        server.main()
    else:
        runner()
