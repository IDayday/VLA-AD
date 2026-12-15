"""Small, offline Alpamayo2 Super VQA probe on the same four target crops."""
import time
import argparse
import os
import torch
import numpy as np
from PIL import Image
from alpamayo2_super import helper, text_tasks
from alpamayo2_super.config import Alpamayo2SuperConfig
from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
from cohort import WORK, REC, lines, read, save

MODEL='/mnt/LLM_weight/alpamayo2'
CAMERAS={'CAM_L0':0,'CAM_F0':1,'CAM_R0':2,'CAM_L2':3,'CAM_R2':5}
RIDER='Is the cyclist facing toward the camera (face and handlebars visible) or away from it (back visible)? Answer with exactly one of: front, rear, unclear.'
OBJECT='What is the main object at the center of these zoomed road images? Give only one word: vehicle, cyclist, pedestrian, dog, robot, construction, sign, obstacle, other, absent.'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rank',type=int)
    args=parser.parse_args()
    start=time.monotonic()
    cfg=Alpamayo2SuperConfig.from_pretrained(MODEL,vlm_name_or_path=MODEL,local_files_only=True)
    model,info=Alpamayo2Super.from_pretrained(MODEL,config=cfg,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'},local_files_only=True,output_loading_info=True)
    for key in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']:
        if info.get(key):
            raise ValueError(str(info[key])[:400])
    model.eval()
    load=time.monotonic()-start
    print('super loaded',round(load,1))
    if args.rank is None:
        rows=lines(WORK/'cohort.jsonl')
        selected=([r for r in rows if r['split']=='direction']+
                  [r for r in rows if r['split']=='calibration' and len(r['actors'])==1][:12])
        receipt=REC/'super.json'
    else:
        selected=lines(WORK/'super-riders.jsonl')[args.rank::16]
        receipt=WORK/'super-riders'/f'{args.rank:02}.json'
        assert all(r['category']=='R-2' for r in selected)
    answers=[]
    for i,r in enumerate(selected):
        if args.rank is not None and i==1:
            wait_start=time.monotonic()
            while not (receipt.parent/'passed.json').exists():
                if (receipt.parent/'abort.json').exists() or time.monotonic()-wait_start>600:
                    raise RuntimeError('Super pilot was not cleared')
                time.sleep(2)
        sid=r['sample_id']
        folder=WORK/'pixels'/sid
        cam=read(folder/'metrics.json')['cameras'][0]
        with Image.open(folder/'board.jpg') as im:
            crops=np.stack([np.asarray(im.crop((224*j,160,224*j+224,320))) for j in range(4)])
        data=dict(camera_indices=torch.tensor([CAMERAS[cam]]),
                  image_frames=torch.from_numpy(crops).permute(0,3,1,2)[None])
        question=RIDER if args.rank is not None or r['split']=='direction' else OBJECT
        before=time.monotonic()
        inputs=text_tasks.prepare_vqa_inputs(data,model.config,model.tokenizer,question)
        tokens=helper.to_device(inputs['tokenized_data'],'cuda:0')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            reply=model.vlm.generate(**tokens,max_new_tokens=10,do_sample=False,
                                     pad_token_id=model.tokenizer.pad_token_id)
        text=model.tokenizer.decode(reply[0,tokens['input_ids'].shape[1]:],skip_special_tokens=True).strip()
        answers.append(dict(sample_id=sid,question=question,answer=text,seconds=time.monotonic()-before,cam=cam))
        print(len(answers),text[:50])
        save(receipt,dict(model=MODEL,load=load,answers=answers,device=os.getenv('CUDA_VISIBLE_DEVICES'),
                          peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':
    main()
