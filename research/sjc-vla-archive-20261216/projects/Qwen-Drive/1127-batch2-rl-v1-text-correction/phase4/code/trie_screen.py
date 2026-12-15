"""Native-position, token-at-a-time tree replay for grounded search proposals.

Only the unchanged official replay service may certify a text pair.
"""
import time
from copy import deepcopy
from state import DATA,WORK3,SEEDS,MAIN_SEED,read,write,case,original

def infer_batch(folder,gpu):
    import torch
    from inference import load_scene
    from audit import input_signature,signature
    spec=read(folder/'batch.json'); t=spec['token']; c=case(t)
    chunk=spec.get('token_block',1);batched_noise=spec.get('batched_noise',False)
    assert chunk in (1,2,4)
    old=original(c); scene,idx=load_scene(c['query']);assert idx==old['input']
    policy=gpu();model=policy.model;vlm=model.vlm;proc=model.processor
    start=time.monotonic();output={}
    with torch.inference_mode():
        src=policy.prepare(scene);assert input_signature(src)==old['processed_input_sha256']
        inp={k:v.to(model.device) if torch.is_tensor(v) else v for k,v in src.items()}
        prompt=inp['input_ids'];n=prompt.shape[1]; xyz=model._rope_positions(prompt,inp['image_grid_thw'])[:,:,-1]
        seedpref=vlm.generate(input_ids=prompt,pixel_values=inp['pixel_values'],image_grid_thw=inp['image_grid_thw'],
                  mm_token_type_ids=model._modality_ids(prompt),max_new_tokens=1,min_new_tokens=0,do_sample=False,num_beams=1,
                  repetition_penalty=1.,use_cache=True,return_dict_in_generate=True,eos_token_id=[proc.im_end_id,model.config.vlm_config.text_config.eos_token_id])
        pref=seedpref.past_key_values;assert pref.get_seq_length()==n
        tree={};prefix=old['assistant_text'][:-len(old['reasoning'])];mask=torch.ones((1,n+old['generation_token_limit']+2),dtype=torch.long,device=prompt.device)
        for o in spec['options']:
            text=o['text'];content=proc.tokenizer.encode(prefix+text,add_special_tokens=False)
            assert proc.tokenizer.decode(content,skip_special_tokens=False,clean_up_tokenization_spaces=False)==prefix+text
            node=tree
            for val in content:node=node.setdefault(val,{})
            node.setdefault('output',[]).append(o['key'])
        ending=[proc.im_end_id]+list(proc.newline_ids)
        steps=[0]
        def run(node,cache,depth):
            if 'output' in node:
                final=cache if len(node)==1 else deepcopy(cache)
                vlm(input_ids=torch.tensor([ending],device=prompt.device),past_key_values=final,
                    cache_position=torch.arange(n+depth,n+depth+len(ending),device=prompt.device),use_cache=True,logits_to_keep=1)
                assert final.get_seq_length()==n+depth+len(ending)
                kvcache=model._scene_cache(final);anchor=xyz+depth+len(ending);rows={}
                if batched_noise:
                    seeds=sorted(SEEDS);assert seeds==list(range(seeds[0],seeds[0]+3))
                    p=model._plan_from_cache(kvcache,anchor,inp,3,model.config.num_inference_steps,seeds[0])
                    rows={str(s):p[i,4:40:5].tolist() for i,s in enumerate(seeds)}
                else:
                    for s in SEEDS:
                        p=model._plan_from_cache(kvcache,anchor,inp,1,model.config.num_inference_steps,s)
                        rows[str(s)]=p[0,4:40:5].tolist()
                for k in node['output']:output[k]=rows
                del final,kvcache
            children=[child for child in node if child!='output']
            for i,child in enumerate(children):
                nxt=cache if i==len(children)-1 else deepcopy(cache)
                series=[child];leaf=node[child]
                while len(series)<chunk and 'output' not in leaf and len(leaf)==1:
                    token=next(iter(leaf));series.append(token);leaf=leaf[token]
                aug=depth+len(series)
                if len(series)==1:
                    pos=torch.cat((torch.full((1,1,1),n+depth,dtype=torch.long,device=prompt.device),(xyz+aug).unsqueeze(-1)),dim=0)
                else:
                    step=torch.arange(1,len(series)+1,dtype=torch.long,device=prompt.device).view(1,1,-1)
                    pos=torch.cat((step+n+depth-1,xyz.unsqueeze(-1)+depth+step),dim=0)
                vlm(input_ids=torch.tensor([series],device=prompt.device),past_key_values=nxt,position_ids=pos,
                    attention_mask=mask[:,:n+aug],mm_token_type_ids=torch.zeros((1,len(series)),dtype=torch.long,device=prompt.device),
                    use_cache=True,logits_to_keep=1)
                steps[0]+=1;run(leaf,nxt,aug)
        run(tree,pref,0)
    write(folder/'screen-actions.json',{'token':t,'approximate':True,'method':'native_token_tree','token_block':chunk,'batched_noise':batched_noise,'runs':output,'text_forward_steps':steps[0],'wall_s':time.monotonic()-start})
    return folder
