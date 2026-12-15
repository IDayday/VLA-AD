"""Re-decode one native observation on an assigned card and check DSW-to-DLC agreement."""
import argparse
from unittest.mock import patch
import numpy as np
import hug_candidates
from hug_board import DIRECTORY,select
from study_common import TASK,digest,load,save


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank",type=int,required=True)
    p.add_argument("--run",required=True)
    args=p.parse_args()
    rows=select("development",args.rank,16)
    cache=TASK/"tmp/hug-accept"/args.run
    with patch.object(hug_candidates,"DIRECTORY",cache):hug_candidates.generate(rows)
    for r in rows:
        ident=r["id"]
        fresh=cache/"candidates"/(ident+".json")
        dest=DIRECTORY/"candidates"/(ident+".json")
        actual=load(fresh)
        if not dest.exists():save(dest,actual,immutable=True)
        ref=load(dest)
        maxdiff=max(float(abs(np.asarray(x["native"])-np.asarray(y["native"])).max()) for x,y in zip(ref["actions"],actual["actions"],strict=True))
        lang_ok=ref["turns"]==actual["turns"]
        if ref["input_sha256"]!=actual["input_sha256"] or maxdiff>.001 or not lang_ok:
            raise ValueError(f"DSW/16-card numerical parity failed for {ident}: {maxdiff}, {lang_ok}")
        save(cache/f"rank-{args.rank:02}.json",{"status":"passed","id":ident,"rank":args.rank,
             "raw_max_abs":maxdiff,"turns_match":lang_ok,"new_sha256":digest(fresh),"reference_sha256":digest(dest),
             "compared_to_existing":fresh.resolve()!=dest.resolve() and ref["wall_seconds"]!=actual["wall_seconds"]})
