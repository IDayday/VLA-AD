"""Local visual description. Neither the designed class nor the prior verdict is in the prompt."""
import argparse
import time
import re
from PIL import Image
from cohort import WORK, lines, read, save, digest

MODEL='/mnt/LLM_weight/Qwen/Qwen3-VL-8B-Instruct'
FIELDS = {
    'object':'vehicle cyclist pedestrian dog robot construction sign obstacle other absent',
    'view':'front rear left right mixed unclear na',
    'visible':'clear partial hidden',
    'ground':'road edge impossible unclear',
    'identity':'stable changed unclear',
    'quality':'ok minor severe unclear'
}


def prompt(n):
    views = 'Row 2 is the same region after editing.' if n==1 else (
        f'Rows 2 through {n+1} are the edits in different cameras, one camera per row.')
    overview = 'edited left and original right' if n==1 else 'two different edited views'
    return f"""Inspect this dashcam comparison. First row: original crops in time order.
{views} Each row has four time steps, left to right. Gray means outside this view.
Two wide images show scene context ({overview}). Last strip shows wider edited crops.
Focus on the CENTER of the zoomed crops in the SECOND ROW. Identify ONLY the newly inserted object. Ignore all other cars in the wide images.
For roadworks with cones or barriers select construction. A cyclist includes a human riding a bicycle.
Use front if you see the face and handlebars or headlights facing the camera, rear for back or taillights. Left/right means direction of the nose in profile. Use na for static objects.
Check if it is visible in two or more frames, actually on the ground, stable within and across views. Impossible means floating, embedded in a hedge, wall, poles, etc. Severe includes major duplication or distortion. Do not penalize ordinary blur or blank cells.
Answer using exactly six labeled fields in the order below. Select ONE of the allowed words for each. Only view can be na. No explanation.
""" + '\n'.join(k+': '+v for k,v in FIELDS.items())


def parse(text):
    words=[w for w in re.findall('[a-z]+',text.lower()) if w not in FIELDS]
    if len(words)==6 and all(v in allowed.split() for v,allowed in zip(words,FIELDS.values())):
        return dict(zip(FIELDS,words))
    return None


def load_model():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    processor.tokenizer.padding_side='left'
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'},
        local_files_only=True).eval()
    return model,processor


def describe(rows,model,processor):
    import torch
    images,texts=[],[]
    for r in rows:
        folder=WORK/'pixels'/r['sample_id']
        with Image.open(folder/'board.jpg') as im:
            images.append(im.convert('RGB'))
        question=prompt(len(read(folder/'metrics.json')['cameras']))
        messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=question)])]
        texts.append(processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True))
    inputs=processor(images=images,text=texts,padding=True,return_tensors='pt').to('cuda:0')
    with torch.inference_mode():
        result=model.generate(**inputs,do_sample=False,max_new_tokens=42,use_cache=True)
    return processor.batch_decode(result[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)


def run(rows,folder,batch_size):
    import torch
    start=time.monotonic()
    model,processor=load_model()
    print('loaded',round(time.monotonic()-start,2),flush=True)
    for i in range(0,len(rows),batch_size):
        batch=rows[i:i+batch_size]
        started=time.monotonic()
        texts=describe(batch,model,processor)
        elapsed=time.monotonic()-started
        for row,answer in zip(batch,texts,strict=True):
            sid=row['sample_id']
            board=WORK/'pixels'/sid/'board.jpg'
            record=dict(sample_id=sid,raw=answer,description=parse(answer),seconds=elapsed/len(batch),
                        board_sha256=digest(board))
            save(folder/(sid+'.json'),record)
        print(i+len(batch),round(elapsed,2),torch.cuda.max_memory_allocated()//2**20,texts[:2],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--limit',type=int,default=8)
    parser.add_argument('--batch',type=int,default=4)
    args=parser.parse_args()
    rows=[r for r in lines(WORK/'cohort.jsonl') if r['split'] in ('direction','calibration')]
    run(rows[:args.limit],WORK/args.folder,args.batch)
