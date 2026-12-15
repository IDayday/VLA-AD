"""Submit immutable phase-six repair batches and keep the pilot single-card receipt."""
import argparse
import subprocess
import sys

from prepare import REC, TASK, WORK, digest, read, write

POOL = TASK.parent.parent / "compute-pool"
sys.path.insert(0,str(POOL))
from poollib.common import Pool, read as pool_read
from poollib.queue import submit

GROUP = "wm2-p6-video-repair"
STATE = Pool(POOL/"pools/main")
MARKER = "/dev/shm/wm2-p3-navsafe-no-h51-20261214"
RENDER_SOURCES = ("code/run.sh","code/render_node.py","code/render_shard.py","code/phase3/render_job.py")


def submit_task(name, argv, gpus, cpus, ram, files, after=(), gates=(), timeout=10800, priority=102):
    ident = f"{GROUP}-{name}"
    path = STATE.path/"tasks"/f"{ident}.json"
    if path.exists():
        return pool_read(path)
    spec = submit(STATE,list(map(str,argv)),cpus,ram,gpus=gpus,ident=ident,group=GROUP,
                  priority=priority,cwd=str(TASK),labels={"mode":"production"},
                  after=list(after),requires_status=[dict(path=str(p),status="PASS") for p in gates],
                  required_paths=[MARKER,"/usr/local/PPU_SDK/envsetup.sh"],
                  code_files=[str(TASK/p) for p in files],
                  timeout_seconds=timeout,stall_seconds=3600)
    write(REC/f"{name}-task.json",spec)
    print("SUBMITTED",ident,flush=True)
    return spec


def book(name, rows):
    sys.path.insert(0, str(TASK.parent/"1211-batch1-edge_six_view_synthesis/code"))
    sys.path.insert(0, str(TASK/"code/phase3"))
    from budget import register
    register(f"{GROUP}-{name}","reserve",rows,"用户批准的第六阶段修复。复用底片、可用镜头和安全验收过的专家轨迹。")
    sys.path.pop(0)
    sys.path.pop(0)


def pilot_sample(rows):
    return next(r for r in rows if r["category"]=="R-2" and len(r["cameras"])==1 and not r["retained"])


def dsw(batch):
    root = WORK / batch
    state = read(root/"ready.json")
    rows = state["episodes"]
    book(batch,rows)
    samples = [pilot_sample(rows)] if batch=="pilot" else rows
    cameras = [cam for sample in samples for cam in sample["cameras"]]
    assert len(cameras)<=2
    items = root/"dsw.jsonl"
    write(items,cameras,jsonl=True)
    out = root/"dsw-rendered"
    if not (root/"dsw.json").exists():
        if not all((out/(cam["sample_id"]+".json")).is_file() for cam in cameras):
            subprocess.run(["bash","code/run.sh","render_shard",str(items),str(out),"--steps","30","--seed","1212"],
                           cwd=TASK,check=True)
        prior={f"{sample['sample_id']}--{view['camera']}":read(view["old"])
               for sample in samples for view in sample["views"]}
        saved=[]
        for cam in cameras:
            ident=cam["sample_id"]
            proof=read(out/(ident+".json"))
            assert proof["manifest_sha256"]==digest(items) and proof["video_sha256"]==digest(out/(ident+".mp4"))
            assert 0<proof["edited_frames"]==prior[ident]["edited_frames"] and proof["sample_id"]==ident
            assert all((out/ident/f"{i:02}.png").is_file() for i in range(cam["num_frames"]))
            saved.append(dict(camera=ident,seconds=proof["seconds"],output_sha256=proof["video_sha256"],
                              frames=cam["num_frames"],edited_frames=proof["edited_frames"]))
        write(root/"dsw.json",dict(status="PASS",sample_id=samples[0]["sample_id"],
                                  sample_ids=[r["sample_id"] for r in samples],input_sha256=digest(items),renders=saved))
    print(read(root/"dsw.json"),flush=True)


def render(batch):
    root = WORK / batch
    readiness = read(root/"ready.json")
    rows = readiness["episodes"]
    assert digest(root/"episodes.jsonl")==readiness["manifest_sha256"]
    if batch!="pilot":
        assert digest(readiness["ground_check"])==readiness["ground_sha256"]
    if "traffic_overlap_check" in readiness:
        assert digest(readiness["traffic_overlap_check"])==readiness["traffic_overlap_sha256"]
    book(batch,rows)
    manual = pilot_sample(rows)["sample_id"] if batch=="pilot" else None
    manifest = root/"queued-cameras.jsonl"
    write(manifest,[cam for r in rows if r["sample_id"]!=manual for cam in r["cameras"]],jsonl=True)
    gates = [root/"ready.json",WORK/"pilot/dsw.json"]
    rev = "r3" if batch=="pilot" else "r2"
    return submit_task(f"{batch}-render-{rev}",
        ["bash","code/run.sh","phase3/render_job",manifest,root/"run","--expected-sha256",digest(manifest)],
        16,80,1024,RENDER_SOURCES,gates=gates,timeout=28800,priority=100 if batch=="pilot" else 102)


def assemble(batch):
    root = WORK/batch
    rev = "r3" if batch=="pilot" else "r2"
    assy_rev = "r4" if batch=="pilot" else "r2"
    return submit_task(f"{batch}-assemble-{assy_rev}",
        ["bash","code/run.sh","phase6/qa","assemble",batch,"--workers","12"],0,36,140,
        ("code/run.sh","code/phase6/prepare.py","code/phase6/qa.py","code/build_training.py","code/verify_index.py"),
        after=[f"{GROUP}-{batch}-render-{rev}"],gates=[root/"run/complete.json"],priority=100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("dsw","render","assemble"))
    p.add_argument("batch")
    args = p.parse_args()
    {"dsw":dsw,"render":render,"assemble":assemble}[args.action](args.batch)


if __name__ == "__main__":
    main()

