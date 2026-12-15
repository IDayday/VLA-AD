"""Verify full-split inputs and the official scorer on real TEST and TRAIN scenes."""
import time

from full_eval import load
from full_prepare import ROOT
from infer_stable import Runner
from prepare import MAIN, read, write
from score_campaign import score_case


def main():
    scheme=read(ROOT/"schedule.json")["schemes"][0]
    runner=Runner()
    probes=(("test-00000",0),("test-00317",7),("train-00000",0),("train-02890",7))
    results=[]
    for part,offset in probes:
        path=ROOT/"inputs"/f"{part}.json.gz"
        while not path.exists():
            time.sleep(3)
        case=load(path)[offset]
        token=case["query"]["token"]
        ref=case["reference"][str(MAIN)]
        inputs=runner.scene(case)
        with runner.visit():
            original=runner.run(inputs,case,None,(MAIN,))
            assert original["turn"]["generated_token_ids"] == ref["generated_token_ids"]
            assert original["plans"][str(MAIN)] == ref["submitted_trajectory"]
            assert score_case(case,original["plans"][str(MAIN)]) == case["old"]
            output=runner.run(inputs,case,scheme,(MAIN,))
        result=score_case(case,output["plans"][str(MAIN)])
        results.append({"part":part,"token":token,"output":output,"score":result})
        print(part,token,case["old"]["score"],result["score"],len(output["turn"]["generated_token_ids"]),flush=True)
    write(ROOT/"smoke.json",{"status":"accepted","scheme":scheme,"samples":results})


if __name__ == "__main__":
    main()
