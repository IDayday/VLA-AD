"""Replicate a real developed scene on each pool-allocated device."""
import argparse
import sys
from types import SimpleNamespace

import numpy as np

import run_model
from data import INPUT, OUTPUT, PACKAGE, read, save


def main(rank):
    sys.path.insert(0,str(PACKAGE/"src"))
    from dlc_scope import require
    job,_=require()
    # Keep the engineering replica separate from the six DSW samples and from
    # held-out production. A complete model and both heads execute on this rank.
    run_model.OUTPUT=OUTPUT/"dlc-smoke"/job/f"device-{rank:02d}"
    run_model.main(SimpleNamespace(split="smoke",stage="infer",rank=0,world_size=1,parity=False))
    token=read(INPUT/"smoke-visual.json")["cases"][0]["token"]
    candidate=read(run_model.OUTPUT/"smoke-infer"/(token+".json"))
    reference=read(OUTPUT/"development-infer"/(token+".json"))
    assert candidate["processed_input_sha256"]==reference["processed_input_sha256"]
    assert len(candidate["actions"])==len(reference["actions"])==10
    deviations={}
    for x,y in zip(candidate["actions"],reference["actions"],strict=True):
        for field in ("branch","branch_candidate_index","action_seed","expert_noise_sha256","head"):
            assert x[field]==y[field],f"{field} differs at device {rank}"
        xt,yt=np.asarray(x["native_trajectory"]),np.asarray(y["native_trajectory"])
        assert xt.shape==yt.shape==(50,3) and np.isfinite(xt).all()
        deviations[f"{x['branch']}-{x['branch_candidate_index']}"]=float(np.linalg.norm(xt[:,:2]-yt[:,:2],axis=1).max())
    save(run_model.OUTPUT/"parity.json",{"rank":rank,"token":token,"input_sha256":candidate["processed_input_sha256"],
         "same_action_seeds_and_noise":True,"max_xy_m_to_dsw_by_branch":deviations})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("rank",type=int)
    main(p.parse_args().rank)
