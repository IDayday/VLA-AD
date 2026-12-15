"""Inspect zoomed training crops as a separate image, with the source and context alongside."""
import re
import time
from PIL import Image
from cohort import WORK, read, lines, save, digest
from judge import load_model

OPTIONS = {
    'object': 'vehicle cyclist pedestrian dog robot construction sign obstacle other absent',
    'view': 'front rear left right mixed unclear na',
    'defect': 'missing distorted floating blocked mismatch normal uncertain',
}
QUESTION = """Look closely at the central foreground subject in the FIRST image, four zooms in time order. The SECOND image supplies background: first row original, next row edited, optional additional cameras, then road view and wider crops. Ignore cars outside the central target. Gray cells are out of view.
Identify the new subject. A person on a bike is a cyclist. A small wheeled delivery box is a robot. Orange cones or barriers with or without workers are construction.
For a moving subject, face or headlights toward camera = front, back or taillights = rear, profile with nose pointing left/right = left/right. Static objects = na.
Check for disappearance, impossible shape or duplication, floating or in bushes, severe occlusion, inconsistent identity or direction. Use uncertain if the picture is ambiguous.
Use exactly these four lines, choose ONE alternative in each of the first three and give a short visual observation in the last.
object: vehicle/cyclist/pedestrian/dog/robot/construction/sign/obstacle/other/absent
view: front/rear/left/right/mixed/unclear/na
defect: missing/distorted/floating/blocked/mismatch/normal/uncertain
detail: at most eight words"""


def parse(text):
    result={}
    for field, choices in OPTIONS.items():
        found=re.search(r'\b'+field+r'\s*:\s*([a-z]+)',text.lower())
        if not found or found[1] not in choices.split():
            return None
        result[field]=found[1]
    return result


def run(rows,folder,batch_size):
    import torch
    start=time.monotonic()
    model,processor=load_model()
    print('loaded',round(time.monotonic()-start,2))
    messages=[dict(role='user',content=[dict(type='image'),dict(type='image'),dict(type='text',text=QUESTION)])]
    template=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    for i in range(0,len(rows),batch_size):
        before=time.monotonic()
        batch=rows[i:i+batch_size]
        images=[]
        for r in batch:
            with Image.open(WORK/'pixels'/r['sample_id']/'board.jpg') as im:
                board=im.convert('RGB')
            zoom=Image.new('RGB',(448,320))
            zoom.paste(board.crop((0,160,448,320)),(0,0))
            zoom.paste(board.crop((448,160,896,320)),(0,160))
            images.append([zoom,board])
        inputs=processor(images=images,text=[template]*len(batch),padding=True,return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            result=model.generate(**inputs,do_sample=False,max_new_tokens=48,use_cache=True)
        texts=processor.batch_decode(result[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        elapsed=time.monotonic()-before
        for row,answer in zip(batch,texts,strict=True):
            sid=row['sample_id']
            save(folder/(sid+'.json'),dict(sample_id=sid,raw=answer,description=parse(answer),
                 seconds=elapsed/len(batch),board_sha256=digest(WORK/'pixels'/sid/'board.jpg')))
        print(i+len(batch),round(elapsed,2),torch.cuda.max_memory_allocated()//2**20, texts[:1])


if __name__=='__main__':
    items=[r for r in lines(WORK/'cohort.jsonl') if r['split'] in ('direction','calibration')]
    run(items[:12],WORK/'focus-dsw',6)
