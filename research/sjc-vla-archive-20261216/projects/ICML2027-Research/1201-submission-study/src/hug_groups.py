"""Recover original drive/log IDs before scoring the new confirmation set."""
from collections import Counter
from pathlib import Path
from hug_board import BOARD,DIRECTORY,select
from study_common import digest,load,save

NUSC=Path("/mnt/data/nuscene")


def recording_ids():
    nusc={}
    for sub in ("v1.0-trainval","v1.0-test","v1.0-mini"):
        for row in load(NUSC/sub/"scene.json"):
            if row["name"] in nusc and nusc[row["name"]]!=row["log_token"]:
                raise ValueError("Conflicting nuScenes raw log identities")
            nusc[row["name"]]=row["log_token"]
    out={}
    for r in select("all"):
        p=DIRECTORY/"physical"/(r["id"]+".json")
        raw=load(p)["clear"]["reconstruction"]
        ds,clip=raw.split("/",1)
        if ds=="nuscenes":ident=nusc[clip]
        elif ds in ("waymo","kitti360"):ident=clip.split("_")[0]
        elif ds=="pandaset":ident=clip
        else:raise ValueError(ds)
        out[r["id"]]={"group":r["group"],"raw":raw,"recording":ds+"/"+ident,"split":r["split"]}
    return out


if __name__=="__main__":
    mapping=recording_ids()
    seen={v["recording"] for v in mapping.values() if v["split"]=="development"}
    ne=[v for v in mapping.values() if v["split"]=="confirmation"]
    n=Counter(v["recording"] for v in ne)
    report={"roster_sha256":digest(BOARD),"rows":mapping,"confirmation_recording_counts":dict(n),
            "confirmation_roads":len(ne),"confirmation_recordings":len(n),
            "confirmation_roads_disjoint_from_current_development_logs":sum(v["recording"] not in seen for v in ne),
            "confirmation_recordings_disjoint_from_current_development_logs":len(set(n)-seen)}
    save(DIRECTORY/"recording-classes.json",report,immutable=True)
    print({k:v for k,v in report.items() if k.startswith("confirmation_") and isinstance(v,int)},flush=True)
