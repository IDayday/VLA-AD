"""Close image QC against the exact scored list and preserve the verified stream fingerprints."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from source_data import ROOT, digest, read, write


def merge():
    folder=ROOT/"work/images"
    jobs=[read(folder/f"progress-{i}.json") for i in range(3)]
    roster=digest(ROOT/"data/view-check.json")
    code=digest(ROOT/"code/check_views.py")
    assert all(job["roster_sha"]==roster and job["code"]==code for job in jobs)
    files=[folder/f"{i:05}.json" for i in range(sum(job["blocks"] for job in jobs))]
    with ThreadPoolExecutor(12) as pool:
        table=pd.DataFrame.from_records([row for block in pool.map(read,files) for row in block])
    assert table.child.to_list()==[x[0][2] for x in read(ROOT/"data/view-check.json")]
    assert table.child.is_unique and table.images.eq(20).all()
    flagged=Counter(k for flags in table["flags"] for k in flags)
    table["flags"]=table["flags"].str.join("|")
    table.loc[table.image_sha.duplicated(keep="first") & table["flags"].eq(""),"flags"]="duplicate_views"
    file=ROOT/"data/views.csv.gz"
    table.to_csv(file,index=False)
    result=dict(status="PASS",shards=jobs,checked=len(table),images=int(table.images.sum()),
                flags=flagged,duplicate_views=int(table.image_sha.duplicated().sum()),
                pass_count=int(table["flags"].eq("").sum()),digest=digest(file))
    print(result)
    write(ROOT/"records/images.json",result)


if __name__=="__main__":
    merge()
