"""Four resident GPU processes, three CPU scorers, in-memory three-noise replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from paths import MAIN_SEED, PHASE, RUN, SEEDS, case_for, original, read, write
from batch_contract import exclusive

@lru_cache(maxsize=1)
def gpu():
    from inference import Inference
    return Inference().policy

@lru_cache(maxsize=1)
def cpu():
    from scoring import Scoring
    return Scoring()

def infer(path, load_case=case_for):
    from inference import load_scene
    from time import perf_counter
    row = read(path)
    case = load_case(row["token"])
    bases = {s:original(case,s) for s in SEEDS}
    base = bases[MAIN_SEED]
    model = gpu()
    scene, index = load_scene(case["query"])
    assert index == base["input"]
    assert all(b.get("expert_noise") is None for b in bases.values())
    tok = model.model.processor.tokenizer
    text = row["text"]
    ids = base["generated_token_ids"]
    if text is not None:
        assert text.startswith("<think>\n\n</think>\n\n") and text != base["assistant_text"]
        content = tok.encode(text,add_special_tokens=False)
        assert tok.decode(content,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
        ids = [*content, model.model.processor.im_end_id]
    before=perf_counter()
    results, _ = model.recorded(scene,SEEDS,force=ids,max_new_tokens=base["generation_token_limit"])
    elapsed=perf_counter()-before
    out={}
    for seed in SEEDS:
        plan, turn = results["rl",seed]
        b=bases[seed]
        assert turn["processed_input_sha256"]==b["processed_input_sha256"] and turn["expert_noise_sha256"]==b["expert_noise_sha256"]
        assert turn["assistant_text"]==(text if text is not None else b["assistant_text"])
        if text is None:
            assert np.array_equal(plan,b["native_trajectory"]) and turn["mrope_anchor"]==b["mrope_anchor"]
        out[str(seed)]={**turn,"native_trajectory":plan.tolist(),"submitted_trajectory":plan[4:40:5].tolist()}
    write(path.with_name("inference.json"),{"paired_compute_s":elapsed,"runs":out})
    return path

def evaluate(path):
    from geometry import feedback
    from pipeline import assess
    row=read(path); token=row["token"]; case=case_for(token)
    scorer=cpu()
    pred=read(path.with_name("inference.json"))["runs"]
    is_base=row["variant"]=="original"
    baseline=None if is_base else read(path.parents[1]/"original"/"score.json")
    runs={}
    for seed in SEEDS:
        k=str(seed); obs=scorer(case,pred[k]["submitted_trajectory"])
        metrics=obs["metrics"]
        if is_base:
            assert metrics==case["scores"][k]
        targets=None if is_base else baseline["runs"][k]["feedback"]["initial_conflicts"]
        feat=feedback(token,obs,scorer.scorer,targets)
        runs[k]={**obs,"feedback":feat,**assess(case["scores"][k],metrics)}
        if row.get("archive") and (seed==MAIN_SEED or (Path(row["archive"])/f"{seed}.score.json").exists()):
            hist=read(Path(row["archive"])/f"{seed}.score.json")
            assert hist["metrics"]==metrics and hist["simulated_poses"]==obs["simulated_poses"]
    accepted=runs[str(MAIN_SEED)]["pass"] and any(runs[str(s)]["pass"] for s in SEEDS if s!=MAIN_SEED) and all(r["safe"] for r in runs.values())
    write(path.with_name("score.json"),{"runs":runs,"accepted":accepted,"mean_pdms":sum(r["metrics"]["score"] for r in runs.values())/3})
    return path

def main():
    ctx=mp.get_context("spawn")
    with exclusive(RUN/"service.lock"), ProcessPoolExecutor(4,mp_context=ctx) as infer_pool, ProcessPoolExecutor(3,mp_context=ctx) as score_pool:
        pending={}; done=set(); active=set()
        while True:
            jobs=sorted((RUN/"jobs").glob("*/*/request.json"),key=lambda p:(p.parent.name!="original",str(p)))
            for path in jobs:
                if path in active or path in done: continue
                if path.with_name("score.json").exists():
                    done.add(path);continue
                has_pred=path.with_name("inference.json").exists()
                if has_pred and path.parent.name!="original" and not (path.parents[1]/"original/score.json").exists():continue
                pool,fn=(score_pool,evaluate) if has_pred else (infer_pool,infer)
                pending[pool.submit(fn,path)]=path
                active.add(path)
            if not pending:
                if (RUN/"stop").exists() and len(done)==len(jobs):break
                time.sleep(1)
                continue
            finished,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for task in finished:
                p=pending.pop(task); active.remove(p); task.result()
                if p.with_name("score.json").exists():
                    done.add(p)
                    print(p.parent.parent.name,p.parent.name,"scored",flush=True)
if __name__=="__main__":
    main()
