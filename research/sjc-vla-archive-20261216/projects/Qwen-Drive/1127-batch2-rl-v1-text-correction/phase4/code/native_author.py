"""Generate on-distribution English phrasing from a human-reviewed scene card; never modify formal inputs."""
import hashlib,re
from pathlib import Path
from state import read,write,WORK3,DATA
from screen_search import key

def draft(folder,gpu):
    import torch
    from trie_screen import infer_batch
    source=read(folder/'author.json');t=source['token'];policy=gpu();model=policy.model;tok=model.processor.tokenizer
    already=folder/'drafts.json'
    if already.exists(): options=read(already)['options']
    else:
        words=source['words'];original=source['original'];options=[]
        for i,plan in enumerate(source['plans']):
            user=("Rewrite the original driving decision using only the verified observation and the requested maneuver. "
                  "Return one concise natural English driving decision in the style of the original. "
                  "Preserve the current action, its lane and any required yielding condition. Omit extra explanation, headings and new facts.\n"
                  f"Original: {original}\nObservation: {source['fact']}\nRequested maneuver: {plan}\nDriving decision:")
            ids=tok.apply_chat_template([{'role':'user','content':user}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
            if hasattr(ids,'input_ids'):ids=ids.input_ids
            if isinstance(ids,dict):ids=ids['input_ids']
            ids=torch.as_tensor(ids,dtype=torch.long,device=model.device).reshape(1,-1)
            seed=int(hashlib.sha256((str(folder)+str(i)).encode()).hexdigest()[:8],16)
            with torch.inference_mode(),torch.random.fork_rng(devices=[ids.device.index or 0]):
                torch.manual_seed(seed)
                result=model.vlm.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=min(72,max(34,words*3)),
                            min_new_tokens=4,do_sample=True,temperature=.75,top_p=.9,num_return_sequences=3,use_cache=True,
                            pad_token_id=tok.pad_token_id or model.processor.im_end_id,
                            eos_token_id=[model.processor.im_end_id,model.config.vlm_config.text_config.eos_token_id])
            for item in result[:,ids.shape[1]:]:
                raw=tok.decode(item,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                raw=raw.split('<|im_end|>')[0].split('<|endoftext|>')[0].strip()
                if '</think>' in raw:raw=raw.split('</think>')[-1].strip()
                text=raw.strip('"“”').strip()
                if len(text.split()) not in range(4,48) or any(q in text for q in ('<','>','\n','Original:',':','[',']')):continue
                if text[-1:] not in '.!?' or text==original or any(o['text']==text for o in options):continue
                options.append(dict(text=text,key=key(text),construction='native_driver_rationale',action_option=i))
        write(already,{'options':options})
    write(folder/'batch.json',dict(token=t,options=options,fact=source['fact']))
    if options:return infer_batch(folder,gpu)
    write(folder/'screen-actions.json',dict(token=t,approximate=True,runs={},wall_s=0))
    return folder
