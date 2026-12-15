"""Same-scene, single-site residual replacement at a fixed original action anchor."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from paths import MAIN_SEED, RUN, SEEDS, TOKENS, WORK, case_for, original, read, write
from inference import Inference,load_scene
from scoring import Scoring
from pipeline import assess

def positions(row):
    last=row["last_valid_token_index"]
    content=last-len(row["turn_ending_token_ids"])
    return {"content_end":content,"im_end":content+1,"newline":last}

def substitute(vlm,model_layer,position,source,target,context):
    import torch
    state={"hits":0}
    def where(module,args,kwargs):
        ids=kwargs["input_ids"]; cache=kwargs.get("past_key_values")
        offset=kwargs.get("cache_position")
        first=int(offset.reshape(-1)[0]) if offset is not None else int(cache.get_seq_length()) if cache is not None else 0
        state["local"]=position-first if first<=position<first+ids.shape[1] else None
    def replace(module,args,out):
        i=state["local"]
        if i is None:return
        assert torch.equal(out[0,i],source.to(out.device))
        changed=out.clone()
        changed[0,i]=target
        state["hits"]+=1
        return changed
    context.callback(vlm.register_forward_pre_hook(where,with_kwargs=True).remove)
    context.callback(model_layer.register_forward_hook(replace).remove)
    return state

def run(token,policy,scorer):
    import torch
    pair=next(p for p in read(WORK/"accepted-pairs.json")["pairs"] if p["token"]==token)
    case=case_for(token); scene,_=load_scene(case['query'])
    base=original(case); patched=read(WORK.parent/pair["corrected"][str(MAIN_SEED)]["inference"])
    assert all(original(case,s).get("expert_noise") is None for s in SEEDS)
    keys=("content_end","im_end","newline"); layers=(16,24)
    captured={}; control={}; res={}
    for name,row in (("original",base),("full",patched)):
        pos=positions(row); locations=[(l,pos[k]) for l in layers for k in keys]
        outputs,vectors=policy.recorded(scene,SEEDS,locations=locations,force=row["generated_token_ids"])
        captured[name]={(l,k):vectors[l,pos[k]]["h_post_block"] for l in layers for k in keys}
        control[name]={}
        for s in SEEDS:
            plan,turn=outputs['rl',s]
            old=original(case,s) if name=="original" else read(WORK.parent/pair['corrected'][str(s)]['inference'])
            assert np.array_equal(plan,old["native_trajectory"])
            scores=scorer(case,plan[4:40:5].tolist())["metrics"]
            expected=case["scores"][str(s)] if name=="original" else read(WORK.parent/pair['corrected'][str(s)]['score'])["metrics"]
            assert scores==expected
            control[name][str(s)]=scores
    vlm=policy.model.vlm
    for layer,key,identity in [(16,"newline",True)]+[(l,k,False) for l in layers for k in keys]:
        src=captured["original"][layer,key]
        dst=src if identity else captured["full"][layer,key]
        with ExitStack() as context:
            state=substitute(vlm,vlm.model.language_model.layers[layer],positions(base)[key],src,dst,context)
            outputs,_=policy.recorded(scene,SEEDS,force=base["generated_token_ids"])
            assert state['hits']==1
        rows={}
        for s in SEEDS:
            plan,turn=outputs['rl',s]; old=original(case,s)
            assert all(turn[k]==old[k] for k in ("processed_input_sha256","expert_noise_sha256","mrope_anchor","closed_assistant_token_ids"))
            if identity:assert np.array_equal(plan,old["native_trajectory"])
            sc=scorer(case,plan[4:40:5].tolist())
            rows[str(s)]={**assess(old_metrics:=case['scores'][str(s)],sc['metrics']),"metrics":sc['metrics'],
                          "native_trajectory":plan.tolist(),"simulated_poses":sc['simulated_poses']}
        passed=rows[str(MAIN_SEED)]["pass"] and any(rows[str(s)]["pass"] for s in SEEDS if s!=MAIN_SEED) and all(r["safe"] for r in rows.values())
        res["identity" if identity else f"L{layer}_{key}"]={"runs":rows,"accepted":passed,"residual_delta_norm":float(torch.norm(dst.float()-src.float()))}
    write(RUN/"probe"/f"{token}.json",{"token":token,"controls":control,"sites":res,"source_positions":positions(base),"donor_positions":positions(patched)})
    print(token,'probe complete',flush=True)

if __name__=="__main__":
    import sys
    policy=Inference().policy
    scorer=Scoring()
    for t in sys.argv[1:] or TOKENS[:4]:
        run(t,policy,scorer)
