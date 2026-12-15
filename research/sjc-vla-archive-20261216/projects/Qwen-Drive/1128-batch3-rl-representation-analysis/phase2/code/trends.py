"""Compare scalar metric profiles and screening contrasts across layers."""
import csv
from itertools import combinations
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.stats import rankdata

from layers import OUTPUT, LAYERS, POSITIONS, FIRST_WORK, read, write

GROUPS = (65,77,78,100,105,114,146,156)
METRICS = ("energy1","energy5","energy10","same_way","mean_cosine")
CONTRASTS = ((77,100),(100,146),(146,156),(78,105),(78,114))


def full_metrics(site):
    full = site["full"]
    cumulative = full["cumulative"]
    return [cumulative[0], cumulative[4], cumulative[9], full["same_way"], full["mean_cosine"]]


def corr(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    ar, br = rankdata(a), rankdata(b)
    return float(np.corrcoef(ar, br)[0,1])


def summarize(values):
    defined = [v for v in values if v is not None]
    return {"median": median(defined) if defined else None, "min": min(defined) if defined else None,
            "max": max(defined) if defined else None, "defined": len(defined), "total": len(values)}


def main():
    cube = np.empty((16,8,4,5))
    for l, layer in enumerate(LAYERS):
        metrics = read(OUTPUT / f"layer-{layer}/geometry.json")
        for g, group in enumerate(GROUPS):
            for p, position in enumerate(POSITIONS):
                cube[l,g,p] = full_metrics(metrics[str(group)]["sites"][position])
    correlations, wins, contrast_rows = {}, {}, []
    pairs = list(combinations(range(16), 2))
    for i, m in enumerate(METRICS):
        d = cube[...,i]
        flattened = d.reshape(16,32)
        grid = [[corr(a,b) for b in flattened] for a in flattened]
        correlations[m] = {
            "profile": summarize([grid[a][b] for a,b in pairs]),
            "profile_with_31": {layer:grid[l][-1] for l,layer in enumerate(LAYERS)},
            "profile_matrix": grid,
            "by_position": {p:summarize([corr(d[a,:,k],d[b,:,k]) for a,b in pairs])
                            for k,p in enumerate(POSITIONS)},
            "by_group": {g:summarize([corr(d[a,k,:],d[b,k,:]) for a,b in pairs])
                         for k,g in enumerate(GROUPS)},
        }
        winners = np.isclose(d, d.max(axis=2,keepdims=True), rtol=0, atol=1e-12)
        wins[m] = {p:{"first_or_tied":int(winners[:,:,k].sum()),
                      "sole_first":int((winners[:,:,k] & (winners.sum(axis=2)==1)).sum()),
                      "by_layer":winners[:,:,k].sum(axis=1).tolist()}
                   for k,p in enumerate(POSITIONS)}
        for a,b in CONTRASTS:
            values = d[:,GROUPS.index(b)] - d[:,GROUPS.index(a)]
            for p, position in enumerate(POSITIONS):
                v = values[:,p]
                contrast_rows.append({"metric":m,"position":position,"from":a,"to":b,
                                      "positive":int((v>1e-12).sum()),"negative":int((v< -1e-12).sum()),
                                      "tie":int((abs(v)<=1e-12).sum()),"median":float(np.median(v)),
                                      "min":float(v.min()),"max":float(v.max()),"by_layer":v.tolist()})
    with (OUTPUT / "layer-metrics.tsv").open("w", newline="") as stream:
        tsv = csv.writer(stream,delimiter="\t")
        tsv.writerow(["layer","pairs","position",*METRICS])
        for il, ig, ip in np.ndindex(cube.shape[:3]):
            tsv.writerow((LAYERS[il],GROUPS[ig],POSITIONS[ip],*cube[il,ig,ip]))
    np.savez_compressed(OUTPUT / "trends.npz", values=cube, metrics=METRICS, positions=POSITIONS, groups=GROUPS, layers=LAYERS)
    write(OUTPUT / "trends.json",{"groups":GROUPS,"layers":LAYERS,"positions":POSITIONS,
                                  "correlations":correlations,"wins":wins,"contrasts":contrast_rows})


if __name__ == "__main__":
    main()
