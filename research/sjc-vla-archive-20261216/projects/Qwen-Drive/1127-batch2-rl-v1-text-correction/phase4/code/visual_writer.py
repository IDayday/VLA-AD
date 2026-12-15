"""Sample natural continuations of verified maneuver clauses in the original camera context."""
import hashlib
from state import DATA,case,original,read,write
from screen_search import key
from author_search import appropriate

def draft(folder,gpu):
    import torch
    from inference import load_scene
    from audit import input_signature
    from trie_screen import infer_batch
    spec=read(folder/'writer.json');t=spec['token'];c=case(t);old=original(c)
    scene,identity=load_scene(c['query']);assert identity==old['input']
    policy=gpu();model=policy.model;proc=model.processor;tok=proc.tokenizer
    saved=folder/'drafts.json'
    if saved.exists():options=read(saved)['options']
    else:
        raw=policy.prepare(scene);assert input_signature(raw)==old['processed_input_sha256']
        inp={k:x.to(model.device) if torch.is_tensor(x) else x for k,x in raw.items()}
        prompt=inp['input_ids'];preamble=old['assistant_text'][:-len(old['reasoning'])]
        options=[];all_text=[]
        for i,choice in enumerate(spec['branches']):
            start=choice['fragment'];ids=tok.encode(preamble+start,add_special_tokens=False)
            extra=torch.tensor([ids],device=prompt.device)
            full=torch.cat((prompt,extra),dim=1)
            end=proc.im_end_id
            generator_seed=int(hashlib.sha256((t+start).encode()).hexdigest()[:8],16)
            with torch.inference_mode(),torch.random.fork_rng(devices=[model.device.index or 0]):
                torch.manual_seed(generator_seed)
                out=model.vlm.generate(input_ids=full,attention_mask=torch.ones_like(full),
                            pixel_values=inp['pixel_values'],image_grid_thw=inp['image_grid_thw'],
                            mm_token_type_ids=model._modality_ids(full),max_new_tokens=48,min_new_tokens=1,
                            do_sample=True,num_return_sequences=2,top_p=.91,temperature=.78,use_cache=True,
                            eos_token_id=[end,model.config.vlm_config.text_config.eos_token_id],pad_token_id=end)
            for row in out:
                tail=row[full.shape[1]:].tolist();complete=end in tail or model.config.vlm_config.text_config.eos_token_id in tail
                ending=[]
                for v in tail:
                    if v in (end,model.config.vlm_config.text_config.eos_token_id):break
                    ending.append(v)
                text=tok.decode(ids+ending,clean_up_tokenization_spaces=False,skip_special_tokens=False)
                if not text.startswith(preamble+start):continue
                text=text[len(preamble):].strip();all_text.append(dict(text=text,branch=i,complete=complete))
                if not complete or not text.endswith(('.','!')) or any(x in text for x in ('<','>','\n','[',']')):continue
                if not 4<=len(text.split())<=44 or text==old['reasoning'] or any(x['text']==text for x in options):continue
                if not appropriate(text,spec['fact'],choice['action']):continue
                options.append(dict(text=text,key=key(text),construction='camera_conditioned_continuation',branch=i))
        write(saved,{'token':t,'all_generated':all_text,'options':options,'source_input_sha256':old['processed_input_sha256']})
    write(folder/'batch.json',{'token':t,'options':options})
    if options:return infer_batch(folder,gpu)
    write(folder/'screen-actions.json',dict(token=t,approximate=True,method='native_token_tree',runs={},wall_s=0))
    return folder
