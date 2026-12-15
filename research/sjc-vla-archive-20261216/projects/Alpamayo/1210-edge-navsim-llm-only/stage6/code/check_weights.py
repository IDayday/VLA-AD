"""Check exact global source-weight normalization, tail padding and 48-rank coverage."""
from pathlib import Path
import numpy as np
from weighted_data import WeightedDataset
from source_data import ROOT, read, write, digest


def main():
    roster=ROOT/"runs/selected65k-v2-b192-e04/roster.json"
    dataset=WeightedDataset.__new__(WeightedDataset)
    dataset.rows=read(roster)
    dataset.batch=192
    dataset.seed=42
    dataset.shuffle=True
    dataset.pools=None
    reports=[]
    seen=[]
    for epoch in range(4):
        dataset.set_epoch(epoch)
        assert len(dataset)==167424 and len(set(dataset.order))==167328
        assert set(dataset.order)==set(range(167328))
        weights=dataset.normalized_weights
        assert np.allclose(weights.reshape(-1,192).sum(1),192,atol=1e-12)
        assert np.count_nonzero(weights==0)==96
        reference=np.arange(167328,dtype=float)/167328
        values=np.zeros(len(dataset),dtype=float)
        values[:167328]=reference[dataset.order]
        raw=np.array([.5 if dataset.rows[i][0]=="simscale4" else 1. for i in dataset.order])
        expected=np.pad(raw,(0,96)).reshape(-1,192)
        loss=(expected*values.reshape(-1,192)).sum(1)/expected.sum(1)
        # Accelerate shards consecutive 48-example groups across ranks. Four such groups
        # are accumulated before the single DDP average and global gradient clip.
        rank_values=(weights*values).reshape(-1,4,48)
        observed=rank_values.mean((1,2))
        np.testing.assert_allclose(observed,loss,rtol=0,atol=1e-15)
        for start in (0,192,166848,167232):
            for i in range(start,min(start+192,len(dataset))):
                r,w=dataset.row_at(i)
                assert w==weights[i]
        seen.append(tuple(dataset.order[:16]))
        reports.append(dict(epoch=epoch+1,valid=167328,padded=96,steps=872,
                            max_normalization_error=float(abs(observed-loss).max()),
                            last_batch_real=96,last_batch_weight_sum=float(dataset.raw_weight_sums[-1])))
    assert len(set(seen))==4
    write(ROOT/"records/sampling-accepted.json",dict(status="PASS",roster_sha256=digest(roster),
           world_size=48,micro_batch=1,gradient_accumulation_steps=4,global_batch=192,reports=reports))
    print("PASS",reports,flush=True)


if __name__=="__main__":
    main()
