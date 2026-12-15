"""Read just this experiment's job and scientific completion receipts."""
from datetime import datetime, timezone

from prepare import WORK, PROJECT, read

POOL = PROJECT.parent/"compute-pool/pools/main"


def main():
    print(datetime.now(timezone.utc).isoformat())
    for task in sorted((POOL/"tasks").glob("qwen1128-b4-p1-*.json")):
        claim=POOL/"claims"/task.stem
        result=POOL/"results"/task.name
        if result.exists():
            data=read(result)
            print(task.stem, data["status"],data["node"])
        elif (claim/"OWNER.json").exists():
            owner=read(claim/"OWNER.json")
            progress=claim/"PROGRESS.json"
            print(task.stem,"CLAIMED",owner["node"],read(progress) if progress.exists() else "")
        else:
            print(task.stem,"WAITING")
    for stage in ("main","recheck"):
        for p in sorted((WORK/stage).glob("live-*.json")):
            print(stage,read(p))
    admitted=WORK/"node-added.json"
    wait=WORK/"node-wait/RESULT.json"
    if not wait.exists():
        wait=WORK/"node-wait/STATE.json"
    if admitted.exists():
        print("additional node", read(admitted))
    elif wait.exists():
        print("additional node", [(x["job_id"],x["status"]) for x in read(wait)["jobs"]])


if __name__=="__main__":
    main()
