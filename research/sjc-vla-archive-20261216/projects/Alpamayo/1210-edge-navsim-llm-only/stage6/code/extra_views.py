"""Check image streams for separately verified single corrections."""
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from check_views import inspect
from source_data import ROOT, read, write

if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    entries=read(ROOT/"data/single-correction-views.json")[args.shard::args.shards]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(inspect,entries,chunksize=4))
    write(ROOT/"records"/f"extra-views-{args.shard}.json",rows)
    print(len(rows),sum(bool(r["flags"]) for r in rows))
