"""Two-scale zero-shot retrieval, plus DINOv2 identity checks on raw and edited crops."""
import time
from itertools import combinations
import numpy as np
from cohort import WORK, lines, read, save

CLIP = '/mnt/LLM_weight/openai/clip-vit-large-patch14'
DINO = '/mnt/LLM_weight/facebook/dinov2-base'
TEXT = {
    'vehicle':['a car, sedan, SUV or taxi on a road','a pickup truck or a van'],
    'construction':['temporary orange plastic work zone barriers blocking the street','construction cones, barricades and road workers'],
    'bicycle':['a cyclist riding a bicycle on a road','a person on a bike'],
    'human':['a pedestrian standing or walking on a street','a construction worker in a high visibility vest'],
    'animal':['a dog with four legs standing on the pavement','an animal crossing the road'],
    'robot':['a small boxy sidewalk delivery robot on wheels','a wheeled autonomous food delivery machine'],
    'sign':['a no U turn symbol on a traffic sign','a prohibited turn road sign'],
    'debris':['a discarded box, tyre or trash bag on a street','a barrel, crate or garbage bin on the road'],
    'background':['empty asphalt, a wall or a hedge','sidewalk with no objects'],
}
HEADINGS = ['the front of a cyclist riding towards the viewer','a head-on view of a bicycle rider',
            'following a cyclist from behind','the back of a cyclist riding away',
            'a car seen from the front with a grille and headlights','the rear of a car with taillights']


def features(images, clip, dino, text):
    import torch
    import torch.nn.functional as F
    images=torch.as_tensor(images,device='cuda').permute(0,3,1,2).float()/255.
    images=F.interpolate(images,size=(224,224),mode='bicubic',align_corners=False).clamp(0,1)
    def scaled(mean,std):
        return ((images-images.new_tensor(mean)[None,:,None,None])/images.new_tensor(std)[None,:,None,None]).half()
    x=scaled([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
    out=clip.vision_model(pixel_values=x).pooler_output
    sim=F.normalize(clip.visual_projection(out).float(),dim=-1) @ text.T
    score=(sim*clip.logit_scale.float().exp()).cpu().numpy()
    y=scaled([.485,.456,.406],[.229,.224,.225])
    vec=F.normalize(dino(pixel_values=y).last_hidden_state[:,0].float(),dim=-1)
    return score,vec.cpu().numpy()


def summarize(row, metrics, scores, vec):
    actors=[]
    classes=list(TEXT)
    n=len(classes)
    logits=scores[:,:2*n].reshape(-1,n,2).max(-1)
    headings=scores[:,2*n:]
    for a,actual in zip(row['actors'],metrics['actors'],strict=True):
        assert a['track']==actual['track']
        expected='construction' if a['expected'] in ('barrier','cone') else a['expected']
        k=classes.index(expected)
        primary=[x for x in actual['evidence'] if x['primary']]
        index=np.array([x['crop'] for x in primary])
        target=logits[index+1]
        votes=(.65*target+.35*logits[index+2])
        mean=votes.mean(0)
        tail=headings[index+1]
        front=tail[:,:2].mean(1)-tail[:,2:4].mean(1) if expected=='bicycle' else tail[:,4]-tail[:,5]
        paired=[vec[p['crop']+1] @ vec[q['crop']+1] for p,q in combinations(actual['evidence'],2)
                if p['t']==q['t'] and min(p['area'],q['area'])>=400 and min(p['independent'],q['independent'])>.5]
        track=vec[index+1]
        actors.append(dict(track=a['track'],expected=expected,top=classes[mean.argmax()],
          margin=float(mean[k]-np.max(np.delete(mean,k))),gain=float((target[:,k]-logits[index,k]).mean()),
          hits=int((votes.argmax(1)==k).sum()),n=len(primary),frontal=front.tolist(),
          similarity_raw=(track*vec[index]).sum(1).tolist(),temporal=(track[1:]*track[:-1]).sum(1).tolist(),
          paired=[float(v) for v in paired]))
    return dict(sample_id=row['sample_id'],actors=actors)


def run(rows,folder,batch_size):
    import torch
    from transformers import CLIPModel,AutoTokenizer,Dinov2Model
    from torch.nn.functional import normalize
    start=time.monotonic()
    torch.set_num_threads(2)
    clip=CLIPModel.from_pretrained(CLIP,local_files_only=True,use_safetensors=True).eval().half().cuda()
    dino=Dinov2Model.from_pretrained(DINO,local_files_only=True).eval().half().cuda()
    phrases=['a dashcam photo of '+s for pair in TEXT.values() for s in pair]+HEADINGS
    tok=AutoTokenizer.from_pretrained(CLIP,local_files_only=True)
    tokens=tok(phrases,padding=True,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        text=normalize(clip.text_projection(clip.text_model(**tokens).pooler_output).float(),dim=-1)
        print('loaded',round(time.monotonic()-start,2))
        for i in range(0,len(rows),batch_size):
            batch=rows[i:i+batch_size]
            data=[]
            for r in batch:
                with np.load(WORK/'pixels'/r['sample_id']/'crops.npz') as archive:
                    data.append(archive['crops'])
            stack=np.concatenate(data)
            parts=[features(stack[j:j+96],clip,dino,text) for j in range(0,len(stack),96)]
            score,emb=[np.concatenate(x) for x in zip(*parts)]
            if not np.isfinite(score).all() or not np.isfinite(emb).all():
                raise ValueError('Nonfinite features')
            offset=0
            for r,pixels in zip(batch,data):
                meta=read(WORK/'pixels'/r['sample_id']/'metrics.json')
                sel=slice(offset,offset+len(pixels))
                record=summarize(r,meta,score[sel],emb[sel])
                save(folder/(r['sample_id']+'.json'),record)
                offset+=len(pixels)
            print(i+len(batch),round(time.monotonic()-start,2),torch.cuda.max_memory_allocated()//2**20)


if __name__=='__main__':
    run(lines(WORK/'cohort.jsonl')[:12],WORK/'vision-dsw',6)
