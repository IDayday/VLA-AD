"""Collect fully accepted primary-seed results and retain the original baseline comparison."""
from pathlib import Path
import csv
import argparse
from source_data import ROOT,read,write,digest
from stage5_state import checkpoint_receipt,checkpoint_files

RUN=ROOT/"runs/selected65k-v2-b192-e04-r2"
SEED=20261121


def collect(require_complete=False):
    baseline_test=ROOT.parent/"records/navtest-epoch-04.json"
    baseline_hard=ROOT.parent/"stage4/records/navhard-plain-20261121.json"
    baseline=read(baseline_test)
    hard_base=read(baseline_hard)
    assert baseline["status"]==hard_base["status"]=="PASS"
    assert baseline["seed"]==hard_base["seed"]==SEED
    assert baseline["coverage"]==12146 and (hard_base["coverage"],hard_base["pairs"])==(5912,225)
    sources={str(p.relative_to(ROOT.parent)):digest(p) for p in (baseline_test,baseline_hard)}
    columns=["epoch","step","checkpoint","pdms","epdms","navhard","navhard_stage1","navhard_stage2",
             "delta_pdms","delta_epdms","delta_navhard"]
    rows=[]
    for epoch in range(1,5):
        row=dict(epoch=epoch,step=872*epoch)
        test=RUN/f"navtest-epoch-{epoch:02}.json"
        hard=RUN/f"navhard-epoch-{epoch:02}-{SEED}.json"
        if not test.exists() or not hard.exists():
            if require_complete:
                raise ValueError(f"Epoch {epoch} is still awaiting evaluation")
            continue
        t,h=read(test),read(hard)
        ckpt=read(RUN/"train"/f"epoch-{epoch:02}.json")
        checkpoint=Path(ckpt["checkpoint"])
        assert (t["status"],h["status"],ckpt["status"])==("PASS","PASS","PASS")
        assert t["epoch"]==h["epoch"]==epoch and t["step"]==h["step"]==ckpt["step"]==row["step"]
        assert t["seed"]==h["seed"]==SEED and t["coverage"]==12146 and (h["coverage"],h["pairs"])==(5912,225)
        assert t["checkpoint"]==h["checkpoint"]==str(checkpoint)
        files=checkpoint_receipt(checkpoint,48)
        assert files==ckpt["files"] and set(files)==set(checkpoint_files(48))
        for rank in range(48):
            s=read(checkpoint/f"sampler-state-{rank:02}.json")
            assert (s["optimizer_step"],s["rank"],s["world_size"])==(row["step"],rank,48)
        row.update(checkpoint=str(checkpoint),pdms=t["pdms"],epdms=t["epdms"],navhard=h["value"],
                   navhard_stage1=h["stage1"],navhard_stage2=h["stage2"],
                   delta_pdms=t["pdms"]-baseline["pdms"],delta_epdms=t["epdms"]-baseline["epdms"],
                   delta_navhard=h["value"]-hard_base["value"])
        assert all(0<=row[k]<=100 for k in ("pdms","epdms","navhard","navhard_stage1","navhard_stage2"))
        rows.append(row)
        sources.update({str(p.relative_to(ROOT.parent)):digest(p) for p in (test,hard)})
    candidates=[r for r in rows if r["delta_pdms"]>=0 and r["delta_epdms"]>=0]
    chosen=max(candidates,key=lambda r:(r["navhard"],r["epdms"],r["pdms"],-r["epoch"])) if candidates else None
    out=dict(status="PASS" if len(rows)==4 else "PARTIAL",seed=SEED,coverage=dict(navtest=12146,navhard=5912,pairs=225),
             baseline=dict(epoch=4,pdms=baseline["pdms"],epdms=baseline["epdms"],navhard=hard_base["value"]),
             rows=rows,chosen=chosen,selects_using_test=True,sources=sources)
    write(ROOT/"records/primary-results.json",out)
    with (ROOT/"records/primary-results.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(out["status"],rows,flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--require-complete",action="store_true")
    collect(p.parse_args().require_complete)
