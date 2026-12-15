"""Verify every scored sample against the candidate roster before merging."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from source_data import ROOT, digest, load_candidates, read, write


def main():
    path=ROOT/"work/teacher"
    rows=load_candidates()
    code=digest(ROOT/"code/measure.py")
    jobs=[read(path/f"progress-{i}.json") for i in range(3)]
    for job in jobs:
        if job["completed"]!=job["expected"] or job["code"]!=code:
            raise ValueError(job)
    files=[path/f"{i:05}.json" for i in range(sum(j["blocks"] for j in jobs))]
    chunks=[]
    with ThreadPoolExecutor(10) as pool:
        chunk=[]
        for block in pool.map(read,files):
            chunk.extend(block)
            if len(chunk)>=16384:
                chunks.append(pd.DataFrame.from_records(chunk))
                chunk=[]
        if chunk:
            chunks.append(pd.DataFrame.from_records(chunk))
    data=pd.concat(chunks,ignore_index=True)
    assert data.child.tolist()==[r[2] for r in rows] and data.child.is_unique
    data["log"]=[r[4] for r in rows]
    data["partition"]=[r[1] for r in rows]
    data["parent"]=data.child.str.slice(0,16)
    if "error" in data:
        print(data.error.value_counts(),data.loc[data.error.notna(),["child","trace"]].head().to_string())
        data.loc[data.error.notna()].to_csv(ROOT/"records/teacher-errors.csv",index=False)
    output=ROOT/"data/teacher.csv.gz"
    data.to_csv(output,index=False,compression=dict(method="gzip",compresslevel=1))
    data.to_pickle(ROOT/"work/teacher.pkl")
    print(data.describe().T.round(3).to_string())
    print("near VRU",sum(data.vru<7),"moving",sum(data.moving<6),"cross",sum(data.crossing<8),
          "fast",sum(data.speed>5))
    write(ROOT/"records/teacher.json",dict(jobs=jobs,coverage=len(data),digest=digest(output),
          errors=sum(j["errors"] for j in jobs),rows_per_partition=data.partition.value_counts().to_dict()))


if __name__ == "__main__":
    main()
