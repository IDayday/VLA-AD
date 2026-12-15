"""Quantify which training groups and physical directions changed before training F."""
import argparse
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score

from build_banks import ROOT, Sources, read, ref, write


def bank_statistics(names, out):
    src = Sources()
    libraries = {}
    for name in names:
        path = ROOT/"libraries"/name/"COMPLETE.json"
        d = read(path)
        with np.load(d["library"]["path"], allow_pickle=False) as fit:
            shifts = fit["delta"][1:].astype(np.float64)
            labels = fit["labels"].copy()
            slots = fit["slots"].copy()
        magnitudes = np.linalg.norm(shifts,axis=1)
        directions = shifts / np.maximum(magnitudes[:,None],1e-20)
        vectors = directions @ directions.T
        np.fill_diagonal(vectors,-np.inf)
        details = []
        for j, cluster in enumerate(slots):
            rows = labels==cluster
            sessions, counts = np.unique(src.sessions[rows],return_counts=True)
            assert int(rows.sum())==d["groups"][j]["pairs"]
            details.append(dict(slot=j+1,pairs=int(rows.sum()),sessions=len(sessions),
                  maximum_source_session_share=float(counts.max()/counts.sum()),
                  weak_support=bool(rows.sum()<20 or len(sessions)<4),
                  D48_mean_direction_length=d["groups"][j]["mean_direction_length"],
                  physical_RMS=float(magnitudes[j]/np.sqrt(384)),
                  nearest_other_slot=int(vectors[j].argmax())+1 if len(vectors)>1 else None,
                  nearest_other_physical_cosine=float(vectors[j].max()) if len(vectors)>1 else None))
        libraries[name] = (labels,directions,dict(name=name,K=d["K"],bank=ref(path),groups=details,
            active_training_coverage=float((labels[src.active]>=0).mean()),
            empty_physical_slots=int((magnitudes==0).sum()),
            near_duplicate_pairs=int((np.triu(vectors>0.99999,k=1)).sum())))
    comparison = []
    reference, directions, _ = libraries["spherical_k32"]
    for name,(labels,means,d) in libraries.items():
        valid=src.active & (labels>=0)&(reference>=0)
        best=(means@directions.T).max(1)
        comparison.append(dict(name=name,common_active_pairs=int(valid.sum()),
              ARI_on_common_active=float(adjusted_rand_score(reference[valid],labels[valid])),
              nearest_spherical_cosine_median=float(np.median(best)),
              fraction_cosine_ge_0_90=float((best>=.90).mean())))
    write(out,dict(status="PASS_B23_OFFLINE_BANK_GEOMETRY",of_frozen_TRAIN_pairs=2386,
                   banks=[r[2] for r in libraries.values()],relative_to_spherical=comparison,
                   uses_only_offline_TRAIN_geometry=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("names",nargs="+")
    a=p.parse_args()
    bank_statistics(a.names,a.out)
