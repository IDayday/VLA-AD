"""True model, dataset and evaluator fingerprint checks."""
import os
from pathlib import Path
import sys
import time
import numpy as np

from prepare import WORK, MAIN, read, write
from infer import Runner
from score_campaign import score_case


def smoke(rank=0, directory="dsw"):
    begin=time.monotonic()
    cases=read(WORK/"cases.json")
    tokens=[min(t for t,c in cases.items() if c["split"]=="TRAIN"),
            min(t for t,c in cases.items() if c.get("stratum")==0),
            min(t for t,c in cases.items() if c.get("stratum")==6)]
    schemes=read(WORK/"schemes.json")
    names=[f"65-period-32-{m}-{s}" for m,s in (("mean","1"),("unit","1.5"),("covariance","likelihood"),("ot","1"),("mlp","likelihood"))]
    names+=["156-end-96-ot-likelihood"]
    items=tokens if directory=="dsw" else [tokens[rank%3]]
    runner=Runner(vision=False)
    rows={}
    for token in items:
        case=cases[token]
        inputs=runner.scene(case)
        base=runner.run(inputs,case,None,(MAIN,))
        ref=case["reference"][str(MAIN)]
        for key in ("generated_token_ids","mrope_anchor"):
            assert base["turn"][key]==ref[key],(token,key)
        np.testing.assert_array_equal(base["plans"][str(MAIN)],ref["submitted_trajectory"])
        assert score_case(case,base["plans"][str(MAIN)])==case["scores"][str(MAIN)],token
        variants=names if directory=="dsw" else [names[rank%len(names)]]
        for name in variants:
            assert name in schemes
            out=runner.run(inputs,case,name,(MAIN,))
            result=score_case(case,out["plans"][str(MAIN)])
            key=f"{token}/{name}"
            rows[key]=dict(out,score=result)
            print(key,result["score"],flush=True)
        if directory=="dsw":
            runner.vision=True
            with runner.visit():
                for name in variants:
                    out=runner.run(inputs,case,name,(MAIN,))
                    assert out=={k:v for k,v in rows[f"{token}/{name}"].items() if k!="score"},(token,name)
            runner.vision=False
    if directory!="dsw":
        serial=read(WORK/"dsw/rank-0.json")["rows"]
        assert all(r==serial[k] for k,r in rows.items()),rank
    write(WORK/directory/f"rank-{rank}.json",{"status":"accepted","rows":rows,"seconds":time.monotonic()-begin})


if __name__=="__main__":
    smoke(*( (int(sys.argv[1]),sys.argv[2]) if len(sys.argv)>1 else ()))
