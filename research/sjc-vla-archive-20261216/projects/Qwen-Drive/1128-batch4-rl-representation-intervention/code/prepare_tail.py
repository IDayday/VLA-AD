"""Freeze the remaining main-seed work after the scene-based writers exit."""
import time

from pipeline import coord, get_done, settings
from prepare import PROJECT, WORK, read, write

MODES = ("primary","added","eight")


def main():
    pool=PROJECT.parent/"compute-pool/pools/main"
    stop={mode:read(WORK/f"stop-v4-{mode}.json") for mode in MODES}
    assert all(r["Code"]=="Success" and r["RemoteExitCode"]==0 for r in stop.values()),stop
    ids=[f"qwen1128-b4-p1-main-{mode}-v4" for mode in MODES]
    paths=[pool/"results"/f"{key}.json" for key in ids]
    for _ in range(45):
        if all(p.exists() for p in paths):
            break
        time.sleep(1)
    else:
        raise TimeoutError("The three prior tasks still have processes in flight")
    tasks={key:read(path) for key,path in zip(ids,paths)}
    assert all(x["status"]=="FAILED" and x["returncode"] in (-2,130) for x in tasks.values()),tasks
    phase="main"
    root,layout=coord(phase,*settings(phase)[:2])
    completed=get_done(root/"scores")
    inferred=get_done(root/"predictions")
    expected={(t,i) for t,i,_ in layout}
    assert completed<=inferred<=expected
    assert not list((root/"cpu-lock").rglob("*.claim")), "Prior scoring claims are still present"
    pending={}
    count=0
    for token,i,schemes in layout:
        if (token,i) not in inferred:
            pending.setdefault(token,[]).append(i)
            count+=len(schemes)
    blocks=[[t,parts[i:i+2]] for t,parts in pending.items() for i in range(0,len(parts),2)]
    assert {(t,i) for t,parts in blocks for i in parts}==expected-inferred
    scores=sum(len(s) for t,i,s in layout if (t,i) in completed)
    generations=sum(len(s) for t,i,s in layout if (t,i) in inferred)
    write(WORK/"tail-main.json",{"status":"accepted","blocks":blocks,"remaining_inference":count,
                                "retained_scores":scores,"retained_predictions":generations})
    data={key:{"returncode":row["returncode"],"node":row["node"],"time":row["time"]} for key,row in tasks.items()}
    write(WORK/"tail-cutover.json",{"status":"accepted","drained":data,"blocks":len(blocks),
                                  "retained_scores":scores,"retained_predictions":generations})
    print("Tail coverage",len(blocks),count,scores,generations,flush=True)


if __name__=="__main__":
    main()
