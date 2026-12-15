"""Round-trip the frozen roster, perform stratified raw checks and verify the five case panels."""
from hashlib import sha256
from collections import Counter
from pathlib import Path
from io import BytesIO
import json

import pandas as pd
import numpy as np
from PIL import Image

from source_data import ROOT, TASK, SIM_ROOT, frames_at, load_candidates, digest, read, write, retry
from choose import TAGS, TARGETS
from check_views import CAMERAS, inspect
from measure import measure

DATA=ROOT/"data"
RECORDS=ROOT/"records"


def case_summary():
    counts={}
    for name,n in [("navtest",12146),("navhard",5912),("navsafe",280),("hugsim",436),("alpasim",875)]:
        table=pd.read_csv(RECORDS/"cases"/f"{name}.csv")
        assert len(table)==n and table.token.is_unique
        counts[name]=dict(n=n,outcomes=table.outcome.value_counts().to_dict(),events=table.event.value_counts().to_dict())
        if name in ("navtest","navhard"):
            if name=="navhard":
                table=table[table.stage==2]
            counts[name]["diagnostic"]={k:dict(n=len(g),zero=int(g.failure.sum()),offroad=int(g.offroad.sum()),
                good=int(g.success.sum())) for k,g in table.groupby("condition")}
        if name=="hugsim":
            counts[name].update(low_completion=int((table.progress<.5).sum()),
                                collision_and_low=int(((table.progress<.5)&table.collision).sum()),
                                first_view_empty=int(table.empty_first_view.sum()))
        if name=="navsafe":
            counts[name]["unsuccessful"]=table.loc[table.failure,"event"].value_counts().to_dict()
        if name=="alpasim":
            events=table[table.fault & table.offroad.notna()]
            counts[name].update(offroad_and_fault=len(events),
                comparison_available=int((events.lateral_before-events.lateral_earlier).notna().sum()),
                growth=int((events.lateral_before>events.lateral_earlier).sum()),
                early_median=float(events.lateral_earlier.median()),late_median=float(events.lateral_before.median()))
            assert len(events)==73
    write(RECORDS/"cases/summary.json",counts)
    return counts


def check_samples(all_rows,frame):
    checks=[]
    for tag in TAGS:
        group=frame[frame.main==tag].sort_values(["quality","child"])
        for reason,i in [("quality_edge",0),("median",len(group)//2),("largest_jump",group.jump.argmax())]:
            checks.append((tag+"_"+reason,group.iloc[i]))
    for decision in ("offroad","collision","boundary_jump","oscillation","image","quota_or_diversity",
                     "low_detail","chroma_cluster","chroma_patch"):
        rows=frame[frame.decision==decision]
        checks.append((decision,rows.sort_values("quality").iloc[len(rows)//2]))
    for row in frame[frame.selected & frame.single_correction].nlargest(3,"swing").itertuples():
        checks.append(("single_correction",frame.loc[row.Index]))
    results=[]
    for purpose,record in checks:
        row=all_rows[record.name]
        _,part,child,filename,log,end=row
        assert child==record.child
        fresh=measure(row)
        for key in ["speed","score","jump","lat0","yaw0","lat4","yaw4","margin4"]:
            if not np.isclose(fresh[key],record[key],atol=1e-6):
                raise ValueError((key,child,fresh[key],record[key]))
        assert fresh["source_sha"]==record.source_sha
        values=dict(purpose=purpose,child=child,selected=bool(record.selected),decision=record.decision,
                    score=fresh["score"],jump=fresh["jump"],lat0=fresh["lat0"],lat4=fresh["lat4"])
        if record.selected or purpose in ("image","low_detail","chroma_cluster","chroma_patch"):
            check=inspect([row,record.source_sha,record.speed])
            assert check["image_sha"]==record.image_sha and bool(check["flags"])==bool(purpose=="image")
            values.update(flags=check["flags"],min_contrast=check["min_contrast"])
            frames=frames_at(SIM_ROOT/"navsim_logs"/part/filename)
            full=0
            for f in frames[:4]:
                for camera in CAMERAS:
                    path=SIM_ROOT/"sensor_blobs"/part/f["cams"][camera]["data_path"]
                    with Image.open(BytesIO(retry(path.read_bytes))) as im:
                        im.load()
                        full+=1
                    if f is frames[3] and camera=="CAM_F0":
                        values["front"]=str(path)
            values["full_decode"]=full
            from front import event
            measured=event([row,record.source_sha,record.speed])
            assert measured[1]==record.front_sha
            assert np.allclose([measured[2],measured[3],measured[-2],measured[-1]],
                               [record.detail,record.mixed,record.balance,record.tight])
        results.append(values)
    write(RECORDS/"spot-checks.json",results)
    return results


def main():
    roster=read(DATA/"simscale-pdm-65k.json")
    replay=read(RECORDS/"replay.json")
    stats=read(RECORDS/"selection.json")
    assert digest(DATA/"simscale-pdm-65k.json")==stats["roster_sha256"]==replay["sha256"]
    assert replay["status"]=="PASS"
    all_rows=load_candidates()
    fields=["child","parent","speed","score","jump","quality","swing","lat0","yaw0","lat4","yaw4",
            "margin4","source_sha","image_sha","main","single_correction","selected","decision","cone_gap",
            "static_gap","tag_recovery","corrected","cross_traffic","near_exit","exit_time","risk",
            "margin0","history_turn","front_sha","front_flag","detail","mixed","balance","tight","time_to_collision_within_bound","drivable_area_compliance",
            "driving_direction_compliance","no_at_fault_collisions","comfort","images"]
    data=pd.read_csv(DATA/"candidate-audit.csv.gz",usecols=fields,dtype={"parent":str,"child":str})
    accepted=data[data.selected]
    assert data.child.tolist()==[r[2] for r in all_rows] and data.child.is_unique
    assert [all_rows[i] for i in accepted.index]==roster
    assert len(accepted)==65000 and accepted.main.value_counts().to_dict()==TARGETS
    assert accepted.images.eq(20).all() and accepted.image_sha.is_unique
    assert accepted.parent.value_counts().max()==2 and accepted.parent.nunique()==stats["selected"]["parents"]
    assert (accepted.speed>5).sum()==26000
    for col in fields[-6:-1]:
        assert accepted[col].eq(1).all()
    assert accepted.score.min()>=.85
    assert accepted.front_flag.isna().all() and accepted.front_sha.notna().all()
    assert all(k[0]=="simscale4" and k[1].startswith("synthetic_reaction_pdm_v1.0-") and
               k[3]==k[4]+"-"+k[2]+".pkl" and k[5]==11 for k in roster)
    obstacles=accepted[accepted.main=="obstacle"]
    hazards=obstacles.cone_gap<=2.5
    stopped=obstacles.static_gap<=2.5
    assert (hazards|stopped).all()
    counts=case_summary()
    checks=check_samples(all_rows,data)
    jobs={}
    for group,count in [("pdm",3),("actors",3),("images",3),("extra",1),("start",1),("front",3)]:
        for k in range(count):
            job=f"edge1210-s6-{group}-v1-{k}"
            root=TASK.parents[1]/"compute-pool/pools/main"
            result=read(root/"results"/(job+".json"))
            jobdef=read(root/"tasks"/(job+".json"))
            assert result["status"]=="COMPLETE" and jobdef["resources"]["gpus"]==0
            jobs[job]=dict(status=result["status"],code=jobdef["code_files"])
    write(RECORDS/"pool-receipts.json",jobs)
    receipt=dict(status="PASS",coverage={k:v["n"] for k,v in counts.items()},
        scenes_checked=len(checks),unique_spot_ids=len({x["child"] for x in checks}),
        full_decode=sum(x.get("full_decode",0) for x in checks),
        obstacle=dict(cones_or_barriers=int(hazards.sum()),stationary_vehicle=int(stopped.sum()),
                      overlap=int((hazards&stopped).sum())),
        main_recovery_corrected=int(accepted[accepted.main=="recovery"].corrected.sum()),
        projected_exit=int(accepted.near_exit.sum()),cross_traffic=int(accepted.cross_traffic.sum()),
        checksums={name:digest(DATA/name) for name in ["simscale-pdm-65k.json","selected.csv","candidate-audit.csv.gz"]},
        verified_views=int(data.images.sum()),roster_rows=len(roster),unique_parents=int(accepted.parent.nunique()))
    print(receipt)
    write(RECORDS/"accepted.json",receipt)


if __name__=="__main__":
    main()
