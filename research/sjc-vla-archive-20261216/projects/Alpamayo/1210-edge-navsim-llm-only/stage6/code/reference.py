"""Estimate training-only motion envelopes from complete NAVSIM demonstrations."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from source_data import ROOT, NAV_INDEX, frames_at, read, trace_features, write


def load_log(item):
    log, indices = item
    histories = frames_at(NAV_INDEX / f"{log}.inputs.pkl")[2]
    targets = frames_at(NAV_INDEX / f"{log}.targets.pkl")
    return [trace_features(np.vstack((histories[i][0], targets[i][1][1:9]))) for i in indices]


def main():
    groups=defaultdict(list)
    for row in read(ROOT / "data/navsim.json"):
        if row[0]=="navsim6":
            groups[row[3]].append(row[4])
    with ThreadPoolExecutor(max_workers=5) as pool:
        df=pd.DataFrame.from_records([v for group in pool.map(load_log,groups.items()) for v in group])
    assert len(df)==101393
    cols=["jump","max_turn","accel","jerk","lat_acc","swing","peak_speed"]
    bounds={}
    for (speed,curve),g in df.groupby([np.digitize(df.speed,[2.,5.,10.]),np.abs(df.history_turn)>=2]):
        bounds[f"{speed}-{int(curve)}"]=dict(count=len(g),q95=g[cols].quantile(.95).to_dict(),
                                            q99=g[cols].quantile(.99).to_dict(),q999=g[cols].quantile(.999).to_dict())
    out=dict(count=len(df),bins=bounds,above_5=float((df.speed>5).mean()),jump_above_3=float((df.jump>3).mean()))
    write(ROOT/"records/real-reference.json",out)
    print(out,flush=True)


if __name__ == "__main__":
    main()
