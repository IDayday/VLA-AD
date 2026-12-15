"""Freeze scenario strata, prior outputs, and intervention banks."""
from collections import defaultdict
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
BASE = PROJECT / "1126-batch1-baseline"
FORMAL = BASE / "work/sdk20-rerun"
BATCH2 = PROJECT / "1127-batch2-rl-v1-text-correction/phase3/work"
BATCH3 = PROJECT / "1128-batch3-rl-representation-analysis"
WORK = TASK / "work"
sys.path.insert(0, str(BASE / "code"))
from batch_contract import atomic, read, write

SEEDS = (20261121, 20261122, 20261123)
MAIN = 20261122
CUTS = (0, 50, 70, 80, 90, 100)
SIZE = (39, 18, 39, 16, 32, 64, 80)
POPULATION = (74, 34, 75, 49, 2990, 6927, 7326)
METHODS = ("mean", "unit", "covariance", "ot", "mlp")
STRENGTH = ("1", "1.5", "likelihood")


def band(score):
    if score == 0:
        return 0
    return next(i for i, limit in enumerate(CUTS[1:], 1) if score < limit) if score < 100 else 6


def scenarios():
    query = read(BASE / "resources/nav-queries.json")
    binding = read(BASE / "resources/nav-scoring.json")
    tune = {row["token"]: key for key, row in query.items() if "TUNE" in row["splits"]}
    assert len(tune) == 17475
    assert not ({query[k]["log_name"] for k in tune.values()} & {r["log_name"] for r in query.values() if "TRAIN" in r["splits"]})
    by_band = defaultdict(list)
    scores = {}
    for seed in SEEDS:
        path = FORMAL / f"nav-score/v1-train/v1-TUNE/summary/rl-{seed}.csv.gz"
        with gzip.open(path, "rt") as stream:
            scores[seed] = {r["token"]: {k: float(v) for k, v in r.items() if k not in ("token","seed","model")}
                            for r in csv.DictReader(stream)}
        assert scores[seed].keys() == tune.keys()
    for token in tune:
        by_band[band(Decimal(str(scores[MAIN][token]["score"])) * 100)].append(token)
    assert tuple(len(by_band[i]) for i in range(7)) == POPULATION
    rng = np.random.default_rng(20261128)
    pick = {}
    for i, size in enumerate(SIZE):
        rows = sorted(by_band[i], key=lambda t: (query[tune[t]]["log_name"], query[tune[t]]["frame_index"], t))
        interval = len(rows) / size
        positions = np.floor((np.arange(size) + rng.random()) * interval).astype(int)
        assert len(set(positions)) == size
        pick.update({rows[pos]: i for pos in positions})
    assert len(pick) == 288
    index = {r["token"]: r for r in binding["TUNE"] if r["token"] in pick}
    train = {r["token"]: r["label"] for r in read(BATCH2 / "acceptance.json")["rows"] if r["label"] in ("A1","A2")}
    assert len(train) == 457
    paired = set(read(BATCH3 / "work/manifest.json")["rows"])
    cases = {}
    for token, label in train.items():
        row = read(BATCH2 / f"cases/{token}.json")
        cases[token] = dict(row, split="TRAIN", label=label, paired=token in paired, reference={})
    needed = set(tune[t] for t in pick)
    for path in sorted((FORMAL / "nav-inference/v1-train").glob("*/COMPLETE.json")):
        selected = needed.intersection(read(path)["queries"])
        if not selected:
            continue
        with gzip.open(path.parent / "predictions.jsonl.gz", "rt") as stream:
            for line in stream:
                r = json.loads(line)
                if r["query"] not in selected or r["model"] != "rl" or r["seed"] != MAIN:
                    continue
                token = r["token"]
                assert token in pick and token not in cases
                cases[token] = {"query": query[r["query"]], "scoring": index[token], "split":"TUNE",
                                "stratum":pick[token], "scores":{str(s):scores[s][token] for s in SEEDS},
                                "reference":{str(MAIN):compact(r)}}
        needed -= selected
        if not needed:
            break
    assert len(cases) == 745 and not needed
    # Bring frozen noise and replay diagnostics alongside each case.
    from itertools import islice
    request = defaultdict(dict)
    for token in train:
        for seed, lookup in cases[token]["predictions"].items():
            request[lookup["file"]][lookup["line"]] = (token, seed, lookup["sample_id"])
    for file, by_line in request.items():
        with gzip.open(file, "rt") as stream:
            current = 0
            for line, (token, seed, sample) in sorted(by_line.items()):
                row = json.loads(next(islice(stream, line-current, None)))
                assert row["sample_id"] == sample
                current = line+1
                cases[token]["reference"][seed] = compact(row)
    assert all(Path(x["scoring"]["cache_v1"]).is_file() for x in cases.values())
    write(WORK / "cases.json", cases)
    print("Prepared",len(cases),"cases",flush=True)


def compact(row):
    return {k:row[k] for k in ("expert_noise_sha256","expert_noise","generated_token_ids",
                                "processed_input_sha256","submitted_trajectory","mrope_anchor") if k in row}


def banks():
    from sklearn.covariance import ledoit_wolf
    import torch
    torch.set_num_threads(1)
    saved = np.load(BATCH3 / "phase2/work/analysis/representations.npz")
    data = saved["vectors"].astype(np.float64)
    assert data.shape == (156,2,16,4,2560) and list(saved["sides"])==["original","corrected"]
    assert list(saved["positions"]) == ["mean","period","end","newline"]
    lookup = {t:i for i,t in enumerate(saved["tokens"])}
    entries = {}
    for n, members in read(BATCH3 / "work/manifest.json")["groups"].items():
        for position, p in (("period",1),("end",2)):
            x = data[[lookup[t] for t in members],:,:,p]
            u = []
            for layer in range(16):
                delta = x[:,1,layer]-x[:,0,layer]
                _, power, axes = np.linalg.svd(delta,full_matrices=False)
                assert power[min(int(n)//32*32,96)-1]>0
                u.append(axes.T)
            for k in (k for k in (32,64,96) if k <= int(n)):
                name=f"{n}-{position}-{k}"
                tensors=defaultdict(list)
                for layer, axes in enumerate(u):
                    basis=axes[:,:k]
                    left,right=(x[:,side,layer]@basis for side in (0,1))
                    diff=right-left
                    central=diff.mean(0)
                    length=np.linalg.norm(diff,axis=1)
                    unit=(diff[length>0]/length[length>0,None]).mean(0)
                    mu=np.stack([left.mean(0),right.mean(0)])
                    c0,c1=(ledoit_wolf(z)[0] for z in (left,right))
                    white=matrix_power(c0,-.5)
                    half=matrix_power(c0,.5)
                    cov=matrix_power(c1,.5)@white
                    ot=white@matrix_power(half@c1@half,.5)@white
                    for affine in (cov,ot):
                        np.testing.assert_allclose(affine@c0@affine.T,c1,rtol=3e-5,atol=1e-7)
                    scale=np.maximum(left.std(0),1e-6)
                    torch.manual_seed(20261128+int(n)*100000+p*10000+k*100+layer)
                    m=torch.nn.Sequential(torch.nn.Linear(k,16),torch.nn.SiLU(),torch.nn.Linear(16,k))
                    torch.nn.init.zeros_(m[2].weight)
                    torch.nn.init.zeros_(m[2].bias)
                    optim=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
                    src=torch.tensor((left-mu[0])/scale,dtype=torch.float32)
                    tgt=torch.tensor(diff,dtype=torch.float32)
                    for step in range(300):
                        optim.zero_grad()
                        loss=(m(src)-tgt).square().mean()
                        loss.backward()
                        optim.step()
                    values=dict(basis=basis, mean=central, unit=unit*(np.linalg.norm(central)/max(np.linalg.norm(unit),1e-15)),
                                mu=mu, precision=np.stack([matrix_power(c,-1) for c in (c0,c1)]),
                                logdet=np.array([np.linalg.slogdet(c)[1] for c in (c0,c1)]), cov=cov,ot=ot,
                                scale=scale, mlp_loss=loss.detach().item(),
                                w1=m[0].weight.detach().numpy(),b1=m[0].bias.detach().numpy(),
                                w2=m[2].weight.detach().numpy(),b2=m[2].bias.detach().numpy())
                    for key,val in values.items():
                        assert np.isfinite(val).all()
                        tensors[key].append(val)
                path=WORK/"banks"/f"{name}.npz"
                path.parent.mkdir(exist_ok=True)
                with atomic(path) as tmp, tmp.open("wb") as stream:
                    np.savez(stream,**{key:np.asarray(val,dtype=np.float32) for key,val in tensors.items()})
                for method in METHODS:
                    for strength in STRENGTH:
                        entries[f"{name}-{method}-{strength}"] = {"bank":name,"method":method,"strength":strength}
                print("Fitted",name,flush=True)
    assert len(entries)==630
    write(WORK/"schemes.json",entries)


def matrix_power(c,power):
    s,v=np.linalg.eigh((c+c.T)*.5)
    return (v*np.maximum(s,max(s.mean()*1e-8,1e-12))**power)@v.T


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        scenarios()
    else:
        banks()
