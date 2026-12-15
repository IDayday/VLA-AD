"""Bind fresh camera proposals, public dataset locators and exact native response sources."""
import shutil
from pathlib import Path
from release_native_nuplan import key
from study_common import TASK, digest, load, save


def main():
    root=TASK/"reproduction/native_nuplan"
    master=load(root/"cohort.json")
    hashes=master["source_sha256"].copy()
    script=TASK/"src/reactive_vla_policy.py"
    shutil.copyfile(script,root/"src"/script.name)
    hashes[script.name]=digest(script)
    rows=[]
    for i,r in enumerate(load(TASK/"inputs/reactive-vla/locked.json")["scenarios"]):
        result=load(TASK/"results/reactive-vla/locked"/(r["token"]+".json"))
        prediction=TASK/r["source_prediction"]
        if (result["status"]!="accepted" or r["source_sha256"]!=digest(prediction)
                or result["binding"]["source_sha256"][script.name]!=hashes[script.name]):
            raise ValueError("Changed native scientific source")
        controls=[v["submitted_trajectory"] for v in load(prediction)["actions"]]
        rows.append(dict(index=i+1,city=r["city"],db_filename_sha256=key(Path(r["db"]).name),
                         anchor_sha256=key(r["token"]),lead_sha256=key(r["leader"]),lead_speed_m_s=r["lead_speed"],
                         raw_trajectories=controls,canonical_slots=result["canonical_slots"],winner=result["winner_raw_index"],
                         native_qualifications=result["native_qualifications"],
                         native_queries={m:v["n_queries"] for m,v in result["decisions"].items()}))
    if len(rows)!=28:raise ValueError("Incomplete camera recording cohort")
    save(root/"camera-cohort.json",dict(cases=rows,worlds=master["worlds"],one_means="qualified",source_sha256=hashes))


if __name__=="__main__":main()
