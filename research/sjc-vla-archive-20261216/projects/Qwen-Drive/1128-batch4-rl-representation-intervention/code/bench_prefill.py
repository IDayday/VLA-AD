"""Measure lower prompt reuse against the accepted sequential path."""
from contextlib import nullcontext
from statistics import median
import time

from prepare import WORK, MAIN, read, write
from infer import Runner
from prefill_reuse import reuse_lower_prompt
import torch


def main():
    dataset = read(WORK/"cases.json")
    serial = read(WORK/"dsw/rank-0.json")["rows"]
    runner = Runner()
    rows = []
    for token in sorted({s.split("/")[0] for s in serial})[:2]:
        case = dataset[token]
        inputs = runner.scene(case)
        names = ["65-period-32-mean-1","65-period-32-ot-1",
                 "65-period-32-covariance-likelihood","156-end-96-ot-likelihood"]
        for path in ("native","cache","cache","native"):
            with runner.visit():
                context = reuse_lower_prompt(runner.model,inputs["input_ids"].shape[-1]) if path=="cache" else nullcontext({})
                with context as counts:
                    for n,name in enumerate(names):
                        start=time.monotonic()
                        output = runner.run(inputs,case,name,(MAIN,))
                        torch.cuda.synchronize()
                        elapsed=time.monotonic()-start
                        expected = {k:v for k,v in serial[f"{token}/{name}"].items() if k!="score"}
                        assert output==expected, (token,name,path)
                        row=dict(token=token, scheme=name, index=n, path=path, seconds=elapsed,
                                 generation_tokens=len(output["turn"]["generated_token_ids"]))
                        rows.append(row)
                        print(row,flush=True)
            if path=="cache":
                assert counts=={"captured":1,"reused":len(names)-1},counts
    median_by_path={path:median(r["seconds"] for r in rows if r["path"]==path and r["index"]>0)
                    for path in ("native","cache")}
    write(WORK/"prefill-dsw.json",{"status":"accepted","rows":rows,"warm_median_seconds":median_by_path})


if __name__=="__main__":
    main()
