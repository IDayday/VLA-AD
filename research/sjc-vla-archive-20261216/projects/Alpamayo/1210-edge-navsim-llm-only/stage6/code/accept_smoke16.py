"""Inspect saved optimizer, scheduler and every rank's RNG and sampler metadata."""
from pathlib import Path
import gc
import torch
from source_data import ROOT,read,write,digest
from stage5_state import checkpoint_files,checkpoint_receipt

RUN=ROOT/"runs/selected65k-v2-smoke16"


def main():
    receipt=read(RUN/"accepted.json")
    assert (receipt["status"],receipt["world_size"],receipt["resumed"])==("PASS",16,True)
    results=[]
    for epoch,step in [(1,3),(2,6)]:
        folder=RUN/"train"/f"checkpoint-{step}"
        summary=read(RUN/"train"/f"epoch-{epoch:02}.json")
        assert checkpoint_receipt(folder,16)==summary["files"]
        assert set(summary["files"])==set(checkpoint_files(16))
        optimizer=torch.load(folder/"optimizer.pt",map_location="cpu",mmap=True,weights_only=False)
        states=optimizer["state"]
        assert len(states)==464
        step_values={int(s["step"]) for s in states.values()}
        assert step_values=={step},step_values
        for key in ("exp_avg","exp_avg_sq"):
            assert all(s[key].numel()>0 for s in states.values())
        scheduler=torch.load(folder/"scheduler.pt",map_location="cpu",weights_only=False)
        assert scheduler["last_epoch"]==step
        for rank in range(16):
            rng=torch.load(folder/f"rng_state_{rank}.pth",map_location="cpu",weights_only=False)
            assert all(k in rng for k in ("python","numpy","cpu","cuda")),rng.keys()
            sampler=read(folder/f"sampler-state-{rank:02}.json")
            assert (sampler["rank"],sampler["world_size"],sampler["optimizer_step"],
                    sampler["next_epoch"],sampler["epoch_complete"])==(rank,16,step,epoch,True)
            assert sampler["roster_sha256"]==receipt["roster_sha256"]
        results.append(dict(epoch=epoch,step=step,optimizer_states=len(states),
                            scheduler_last_epoch=scheduler["last_epoch"],saved_lrs=scheduler["_last_lr"],
                            rank_rngs=16,rank_samplers=16,checkpoint=str(folder)))
        del optimizer
        gc.collect()
    final=read(RUN/"train/trainer_state.json")
    assert final["global_step"]==6
    record=dict(status="PASS",world_size=16,scope="single-node smoke; cross-node communication untested",
                optimizer_and_scheduler_restored=True,results=results,smoke_receipt=digest(RUN/"accepted.json"),
                formal_submitted=False)
    write(ROOT/"records/smoke16-state-audit.json",record)
    print(record,flush=True)


if __name__=="__main__":
    main()
