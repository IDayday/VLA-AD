"""Contrast local generated and real patches in the four nCoC observation frames.
A retrieval score can route questionable clips to review, never certify them by itself.
"""
from common import *
from camera import input_rgb,HISTORY_INDICES
import argparse
import os,sys
import torch
from PIL import Image,ImageOps
from transformers import CLIPModel, CLIPProcessor
from collections import defaultdict
import numpy as np

MODEL='/mnt/LLM_weight/openai/clip-vit-large-patch14'
TYPES={
    'vehicle':('a passenger car on the street','a car, van or pickup truck'),
    'barrier':('orange construction safety barriers and temporary roadworks fencing','a roadside construction barricade'),
    'cone':('a bright orange traffic cone','a traffic cone with white stripes'),
    'bicycle':('a cyclist riding a bicycle','a bicycle'),
    'human':('a person walking on a street','a road worker wearing a reflective vest'),
    'animal':('a dog crossing a road','a horse or pig on the road'),
    'robot':('a small wheeled delivery robot on the street','a tiny delivery robot on wheels'),
    'sign':('a circular traffic sign with a red border','a no turning traffic sign'),
    'debris':('an obstacle like a crate, discarded tyre, mattress or box on asphalt','a barrel or trash bin or bag in a street'),
    'background':('an empty paved street','plain asphalt or pavement with road markings')}
def target(a):
    name=a['ref']
    if name in ('barrier','cone'):return name
    if name in ('car_1','car_2','taxi'):return 'vehicle'
    if name=='bike':return 'bicycle'
    if name in ('dog','horse','pig'):return 'animal'
    if name in ('robot','coco_robot'):return 'robot'
    if name in ('pedestrian','worker'):return 'human'
    return 'sign' if name.startswith('no_') else 'debris'

def pairs(r,render):
    key=r['sample_id']
    frames=defaultdict(dict)
    for cam in (TASK/'data/staged'/key).glob('CAM_*.json'):
        obs=read(cam)
        path=render/(key+'--'+cam.stem)
        if not obs['objects']:continue
        if not path.exists():raise FileNotFoundError(str(path))
        for a,track in zip(r['actors'],obs['projection_xyxy'],strict=True):
            for t in HISTORY_INDICES:
                x0,y0,x1,y1=track[t]
                area=(x1-x0)*(y1-y0)
                if area<160 or area<=frames[a['id']].get(t,(-1,))[0]:continue
                extra=max(4,int(max(x1-x0,y1-y0)*.18))
                bbox=max(0,x0-extra),max(0,y0-extra),min(832,x1+extra),min(480,y1+extra)
                frames[a['id']][t]=(area,obs['files'][t],path/f'{t:02d}.png',bbox,cam.stem)
    for a in r['actors']:
        expected=target(a)
        for t,(size,src,dst,bbox,cam) in sorted(frames[a['id']].items()):
            def crop(im):return ImageOps.pad(im.crop(bbox),(224,224),method=Image.Resampling.LANCZOS,color=(117,117,117))
            with Image.open(dst) as result:
                yield dict(key=key,track=a['id'],expected=expected,frame=t,camera=cam,area=size),[crop(input_rgb(src)),crop(result.convert('RGB'))]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',type=Path);parser.add_argument('render',type=Path);parser.add_argument('receipt',type=Path)
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    rows=read(args.cases)
    processor=CLIPProcessor.from_pretrained(MODEL,local_files_only=True)
    model=CLIPModel.from_pretrained(MODEL,local_files_only=True,use_safetensors=True).eval()
    labels=list(TYPES)
    prompts=['a dashcam photo of '+phrase for v in TYPES.values() for phrase in v]
    cache=args.receipt.with_suffix('.parts.jsonl')
    allresults=[];counts=Counter()
    cohort=digest(args.cases)
    context=dict(selection_sha256=cohort,render=str(args.render.resolve(strict=True)),model=MODEL)
    version=digest(Path(__file__))
    spec=cache.with_suffix('.config.json')
    if cache.exists():
        if read(spec)!=dict(context,script=version):raise ValueError('Triage cache differs')
        allresults=list(lines(cache))
        if [r['sample_id'] for r in allresults]!=[r['sample_id'] for r in rows[:len(allresults)]]:raise ValueError('Triage cache ordering')
        counts.update(r['status'] for r in allresults)
    else:save_json(spec,dict(context,script=version))
    checked=len(allresults)
    def public_progress():
        if 'COMPUTE_POOL_RUN_DIR' not in os.environ:return
        sys.path.insert(0,'/mnt/workspace/compute-pool')
        from poollib.monitor import progress
        progress(len(allresults),len(rows),'semantic')
    public_progress()
    with torch.inference_mode():
        for r in rows[checked:]:
            result=[];by=defaultdict(list)
            batch=list(pairs(r,args.render))
            for begin in range(0,len(batch),8):
                items=batch[begin:begin+8]
                inputs=processor(text=prompts,images=[im for _,x in items for im in x],padding=True,return_tensors='pt')
                scores=model(**inputs).logits_per_image.float().numpy().reshape(len(items),2,len(labels),2).max(-1)
                for (desc,_),(raw,gen) in zip(items,scores,strict=True):
                    desc.update(source_top=labels[raw.argmax()],edited_top=labels[gen.argmax()])
                    by[desc['track']].append((desc,raw,gen))
            for a in r['actors']:
                views=by[a['id']]
                if len(views)<2:
                    result.append(dict(track=a['id'],flag='REVIEW_TOO_SMALL',expected=target(a)));continue
                i=labels.index(target(a))
                raw=np.mean([v[1] for v in views],axis=0);gen=np.mean([v[2] for v in views],axis=0)
                top=labels[gen.argmax()]
                preferred=sum(x[0]['edited_top']==top for x in views)
                flag='NO_ALERT'
                if top!=target(a) and preferred>=2 and gen.max()-gen[i]>=1.5:flag='HOLD_CLASS_MISMATCH'
                elif gen[i]<gen.max() or gen[i]<=raw[i]:flag='REVIEW_UNCERTAIN'
                result.append(dict(track=a['id'],expected=target(a),top=top,frames=len(views),top_frames=preferred,
                    expected_gain=float(gen[i]-raw[i]),gap_to_top=float(gen.max()-gen[i]),flag=flag,patches=[v[0] for v in views]))
            status='HOLD' if any(x['flag'].startswith('HOLD') for x in result) else 'REVIEW' if any(x['flag']!='NO_ALERT' for x in result) else 'NO_ALERT'
            counts[status]+=1
            allresults.append(dict(sample_id=r['sample_id'],status=status,actors=result))
            if len(allresults)%25==0:
                emit(cache,allresults)
                public_progress()
                print('TRIAGE',len(allresults),len(rows),counts,flush=True)
            if len(rows)<8:print(r['sample_id'],status,[(a['expected'],a.get('top'),a['flag']) for a in result])
    save_json(args.receipt,dict(model=MODEL,scope='patch retrieval triage only, not a visual pass',
        selection_sha256=digest(args.cases),render=str(args.render.resolve(strict=True)),counts=counts,items=allresults))
    emit(cache,allresults)
    public_progress()
    print('TRIAGE_COMPLETE',counts)
if __name__=='__main__':main()
