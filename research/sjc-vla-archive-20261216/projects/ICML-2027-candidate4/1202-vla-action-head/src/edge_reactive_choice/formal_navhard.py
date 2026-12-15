"""Use the native evaluator for all NavHard inputs, sharing only identical in-scene actions."""

from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from formal import ROOT, score
from source_panel import bind, once, read


if __name__=="__main__":
    home=ROOT/"official/NAVHARD"
    registered=read(home/"exports.json")
    parity=ROOT/"exact-native-smoke/complete.json"
    receipt=read(parity)
    if receipt["status"]!="NATIVE_IDENTICAL_ACTION_PARITY":
        raise ValueError("Exact reuse requires the first native parity receipt")
    entry=Path(__file__).with_name("exact_navhard_replay.py")
    command=subprocess.run

    def dispatch(arguments, **options):
        argv=list(arguments)
        if len(argv)>2 and Path(argv[2]).name=="score_policies.py":
            argv[2]=str(entry)
        return command(argv,**options)

    with patch.object(subprocess,"run",dispatch):
        score("NAVHARD","navhard")
    predictions=[read(home/f"{label}.json") for label in registered["files"]]
    tokens=tuple(predictions[0])
    if (len(tokens)!=5912 or any(set(prediction)!=set(tokens) for prediction in predictions)):
        raise ValueError("Invalid formal prediction scope for exact reuse accounting")
    unique=sum(len({np.asarray(p[token],dtype=np.float64).tobytes() for p in predictions}) for token in tokens)
    nominal=len(predictions)*len(tokens)
    once(home/"exact-reuse.json",{"status":"NATIVE_NAVHARD_IDENTICAL_ACTION_REUSE",
                                 "requests":len(tokens),"policy_outputs":nominal,
                                 "unique_scene_plan_pairs":unique,"avoided_identical_replays":nominal-unique,
                                 "reference_probe":bind(parity),"integration":bind(entry),
                                 "native_receipt":bind(home/"native-navhard/complete.json")})
