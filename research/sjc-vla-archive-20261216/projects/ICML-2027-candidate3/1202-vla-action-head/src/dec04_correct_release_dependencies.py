"""Supersede never-started downstream job specs that wait on an impossible legacy status."""
from pathlib import Path
import subprocess
import sys
from dec04_node import ROOT,POOL,NODE,MARKER,OUT
from pack_labels import atomic_json
from residual_panel import read,sha

Q=POOL/"pools/main"
BAD="c3-1204-hug-online-release-v1"
GOOD="c3-1204-hug-online-release-v2"
ORIGINAL=("c3-1204-hug-prior-source-16gate-v1","c3-1204-hug-prior-source-full-v1",
          "c3-1204-hug-prior-source-readout-v1","c3-1204-outage-raw-api-gate-v1")


def main():
    coverage=OUT/"hug-online/full/COVERAGE.json";old=read(Q/"tasks"/(BAD+".json"))
    if (read(coverage)["status"]!="PASS_HUGSIM_STREAMING_COVERAGE" or old["requires_status"]!=[{"path":str(coverage),"status":"PASS"}]
            or (Q/"claims"/BAD/"STARTED.json").exists() or (Q/"results"/(BAD+".json")).exists()):
        raise ValueError("The immutable old condition is not demonstrably unsatisfied")
    outcome=read(Q/"results/c3-1204-hug-online-verify-v1.json")
    if outcome["status"]!="COMPLETE" or outcome["node"]!=NODE:raise ValueError("Missing native coverage verifier completion")
    mapping={k:k.removesuffix("v1")+"r2" for k in ORIGINAL}
    proof={}
    for i,key in enumerate(ORIGINAL):
        source=Q/"tasks"/(key+".json");d=read(source);ident=mapping[key];dest=Q/"tasks"/(ident+".json")
        if ((Q/"claims"/key/"STARTED.json").exists() or (Q/"results"/(key+".json")).exists() or
                d["required_paths"]!=[str(MARKER)] or d["group"]!="c3-1204" or d["requires_status"]):
            raise ValueError("Legacy task had started or does not match this project")
        after=[GOOD] if i in (0,3) else [mapping[ORIGINAL[i-1]]]
        priority=22 if i!=3 else 23
        files=[];prefix="{workspace}/"+str(ROOT.relative_to("/mnt/workspace"))+"/"
        for name,v in d["code_files"].items():
            if not name.startswith(prefix):raise ValueError("Unexpected source location")
            relative=name.removeprefix(prefix)
            if sha(ROOT/relative)!=v:raise ValueError("Scientific executable or plan changed")
            if relative!="src/dec04_node.py":files.append(relative)
        if d["argv"][:4]!=["{python}","-B",prefix+"src/dec04_node.py","run"]:raise ValueError("Unexpected job launcher")
        if not dest.exists():
            r=d["resources"];cmd=[sys.executable,"-B","src/dec04_node.py","--id",ident,"--gpus",str(r["gpus"]),
                                 "--cpus",str(r["cpus"]),"--mem",str(int(r["memory_gb"])),"--priority",str(priority)]
            for f in files:cmd+=["--code",f]
            for p in after:cmd+=["--after",p]
            subprocess.run(cmd+["--",*d["argv"][4:]],cwd=ROOT,check=True)
        current=read(dest)
        if (d["argv"]!=current["argv"] or d["resources"]!=current["resources"] or d["code_files"]!=current["code_files"]
                or current["after"]!=after or current["required_paths"]!=[str(MARKER)] or current["priority"]!=priority):
            raise ValueError("Superseding spec changed the scientific computation")
        proof[key]={"new_id":ident,"old_spec_sha256":sha(source),"new_spec_sha256":sha(dest),"after":after,
                    "legacy_started":False,"identical_science_code_command_allocation":True}
    atomic_json(OUT/"corrected-release-dependencies.json",{"status":"PASS","node":NODE,"coverage":sha(coverage),
                "legacy_release":BAD,"effective_release":GOOD,"never_started_spec_replacements":proof})
    print("verified",len(proof),"unchanged scientific commands",flush=True)


if __name__=="__main__":main()
