"""Inspect a few finished primary views while the dependent cameras continue rendering."""
from common import *
from camera import input_rgb,HISTORY_INDICES
from PIL import Image,ImageDraw
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--render',type=Path)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
base=ROOT/'dlc-run/smoke'
p=args.render or base/'node-000/rendered'
cases=read(ROOT/'conditioned/smoke-inputs/scenes-for-training.json')
out=args.output or base/'early';out.mkdir(exist_ok=True)
for c in cases:
    if c['event']['kind'] not in ['I-2','R-3','V-8']:continue
    key=c['sample_id'];folder=p/(key+'--CAM_F0')
    if not folder.with_suffix('.json').exists():continue
    meta=read(TASK/'data/staged'/key/'CAM_F0.json')
    sheet=Image.new('RGB',(1120,650),'#182a34');pen=ImageDraw.Draw(sheet)
    for j,t in enumerate(HISTORY_INDICES):
        raw=input_rgb(meta['files'][t])
        with Image.open(folder/f'{t:02}.png') as r:
            result=r.convert('RGB')
        for k,im in enumerate([raw,result]):
            sheet.paste(im.resize((280,162)),(j*280,k*190+26))
            pen.text((j*280+4,k*190+7),('source' if k==0 else 'edited')+f' {t}',fill='white')
        boxes=[b[t] for b in meta['projection_xyxy'] if b[t][2]>b[t][0]]
        if boxes:
            crop=(max(0,min(b[0] for b in boxes)-12),max(0,min(b[1] for b in boxes)-12),
              min(832,max(b[2] for b in boxes)+12),min(480,max(b[3] for b in boxes)+12))
            detail=result.crop(crop);detail.thumbnail((278,245))
            sheet.paste(detail,(j*280+(280-detail.width)//2,400))
    file=out/(c['event']['kind']+'.jpg');sheet.save(file,quality=93)
    print(file)

