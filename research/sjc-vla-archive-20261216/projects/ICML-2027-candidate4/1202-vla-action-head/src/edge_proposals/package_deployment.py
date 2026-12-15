"""Bind the deployed calibration checkpoint to real example inputs and independent official predictions."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import torch

from full_eval import external_observation
from source import TASK,read,sha
from train import json_file


def main():
    dst=TASK/"delivery/edge-g2-actual-action";study=TASK/"runtime/edge-full-support"
    lock=read(study/"design/freeze.json");frozen=study/"trained/native-soft-mix-271011/weights.pt"
    key="native-soft-mix-271011";expected=lock["weights"][key]
    if sha(frozen)!=expected:raise ValueError("Requested primary checkpoint differs")
    shutil.copyfile(frozen,dst/"weights.pt");shutil.copyfile(TASK/"src/edge_proposals/model.py",dst/"model.py")
    if sha(dst/"weights.pt")!=expected:raise IOError("Package weight bytes differ")
    mapped,aux,features_sha=external_observation("sft-g2","TEST")
    ix=np.array([0,7000,12145]);view=mapped.gather(ix);ids=mapped.tokens[ix]
    example=dst/"example-features.npz"
    np.savez_compressed(example,tokens=ids,z=view["z"].view(torch.uint16).numpy(),query=view["query"].view(torch.uint16).numpy(),aux=aux[ix])
    reference=study/"evaluation/TEST"/(key+".json")
    if sha(reference)!=read(study/"evaluation/TEST/exports.json")["predictions"][key]:raise ValueError("Changed official model submissions")
    raw=read(reference);gold=np.array([raw[t] for t in ids],np.float32)
    verified=TASK/"runtime/paper-dual-20261204/portable-head-replay.npz"
    subprocess.run([sys.executable,"-B",str(dst/"predict.py"),str(example),str(verified)],check=True)
    with np.load(verified) as z:
        if not np.array_equal(ids,z["tokens"]):raise ValueError("Portable reader reordered source IDs")
        error=float(np.abs(gold-z["poses"]).max())
        if error>1e-4:raise ValueError("Exported policy differs from submitted full trajectory")
        slots=z["slots"].tolist()
    np.savez(dst/"reference-trajectories.npz",tokens=ids,poses=gold)
    board=read(TASK/"results/two-primary-scorecard/current.json")["models"]["G2 actual-action mixed critic"]
    json_file(dst/"manifest.json",{"source_generator":lock["weights"]["original-271011"],"source_policy":key,"checkpoint_sha256":expected,
              "vlm":"Alpamayo 2 Edge, upstream G2 e004 checkpoint-5268","frozen_g2_checkpoint_sha256":"e1019667a2986b6c0e5372ef99dd64d196e1a71f1bc09c7522d3ea69904c40cf",
              "eligible_metrics":board["strict_primary"],"official_scores":board["scores"],"reference_prediction_sha256":sha(reference),
              "feature_binding_sha256":features_sha,"examples":ids.tolist(),"example_selected_slots":slots,
              "max_absolute_example_component_error":error,"files":{p.name:sha(p) for p in [dst/"weights.pt",dst/"model.py",dst/"predict.py",example,dst/"reference-trajectories.npz"]}})
    print(expected,error,slots)


if __name__=="__main__":
    main()
