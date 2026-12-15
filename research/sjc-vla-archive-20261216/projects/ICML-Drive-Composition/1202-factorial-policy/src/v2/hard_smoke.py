"""Check original and synthetic NAVHARD frames with a complete official two-stage group."""
import gzip
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location("composition_v2",Path(__file__).with_name("score.py"))
r=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=r
spec.loader.exec_module(r)


def main():
    t=monotonic()
    split="NAVHARD"
    seed=20261122
    out=r.ROOT/"results/v2/navhard-smoke"
    for name in ("cache","raw"):
        (out/name).mkdir(parents=True,exist_ok=True)
    for key in ("XDG_CACHE_HOME","MPLCONFIGDIR","TMPDIR","NUMBA_CACHE_DIR"):
        os.environ[key]=str(out/"cache")
    all_mapping=r.read_json(r.MAPPING)
    a,b,pairs=min(all_mapping.values(),key=lambda record:(len(record[2]),record[0]))
    mapping={(a,b):[tuple(pair) for pair in pairs]}
    tokens={a,b,*[token for pair in pairs for token in pair]}
    cohort=[row for row in r.read_json(r.BINDING)[split] if row["token"] in tokens]
    groups=r.input_groups(split,cohort)
    schedule=dict(mapping=[a,b,pairs],mode="minimum complete group; tie broken by token",seed=seed,
                  cells=r.CELLS,input_digests={g["id"]:g["qwen_sha256"] for g in groups},
                  code={str(p):r.digest(r.file_bytes(p)) for p in (Path(__file__),Path(r.__file__),r.ROOT/"src/operators.py",
                       r.ROOT/"src/inputs_v1.py",r.HELPER/"score.py",r.HELPER/"aggregate.py")})
    # Unique run hash ensures no use of stale checkpoints after scripts change.
    protocol=r.encoded(schedule)
    runhash=r.digest(protocol)
    r.atomic(out/"protocol.json",protocol)
    r.initialize(split,out/"cache")
    calls=0
    rows=[]
    for group in groups:
        n,k=r.shard(group,split,seed,out,runhash)
        calls+=k
        raw=out/"raw"/(group["id"]+".pkl.gz")
        rows.extend(pickle.loads(gzip.decompress(r.file_bytes(raw))))
        print(f"{group['id']} {n} scenes {k} native calls, {monotonic()-t:.1f}s",flush=True)
    from aggregate import V2_FIELDS,reduce_seed
    raw=pd.DataFrame(rows)
    errors={}
    for cell in r.CELLS:
        data,summary=reduce_seed(raw[raw.cell==cell].copy(),2,mapping)
        if cell in ("aa","bb"):
            model="il" if cell=="aa" else "rl"
            archived=pd.read_csv(r.reference_dir(split)/f"{model}-{seed}.csv.gz",dtype={"token":str}).set_index("token")
            metrics=["score","weight",*V2_FIELDS]
            original=archived.loc[sorted(tokens),metrics].to_numpy(float)
            found=data.set_index("token").loc[sorted(tokens),metrics].to_numpy(float)
            if not np.allclose(original,found,rtol=0,atol=1e-10):
                raise ValueError(f"Official {cell} parity {np.nanmax(abs(original-found))}")
            errors[cell]=float(abs(found-original).max())
    receipt=dict(status="accepted",scenes=len(tokens),groups=1,cells=r.CELLS,
                 native_calls=calls,max_diagonal_error=errors,seconds=monotonic()-t)
    r.atomic(out/"acceptance.json",r.encoded(receipt))
    print(receipt,flush=True)


if __name__=="__main__":
    main()
