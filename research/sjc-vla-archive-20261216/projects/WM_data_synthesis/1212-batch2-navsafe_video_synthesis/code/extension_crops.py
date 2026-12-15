"""Find clear, isolated object views from the training split using 3D annotations."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from PIL import Image
import camera
from geometry import Scene,save_json
from extension_windows import TASK,BASE

out=TASK/'inputs/extension-assets/train'


def main():
    out.mkdir(exist_ok=True,parents=True)
    pool=defaultdict(list)
    all_rows=json.loads((BASE/'scenes-for-training.json').read_text())
    for n,row in enumerate(sorted(all_rows,key=lambda r:(r['log'],r['index']))):
        scene=Scene(row['log'],row['index'])
        gt=scene.origin['anns']
        for i,(box,label) in enumerate(zip(gt['gt_boxes'],gt['gt_names'])):
            x,y,z,l,w,h,yaw=box
            distance=float(np.hypot(x,y))
            if not 3.8<distance<14 or x<-.3:continue
            speed=np.linalg.norm(gt['gt_velocity_3d'][i,:2])
            cos=np.cos(yaw-np.arctan2(y,x))
            if label=='vehicle' and 3.85<l<5.05 and 1.55<w<2.18 and 1.28<h<1.95:
                if cos<-.85:kind='front'
                elif abs(cos)<.45:kind='side'
                else:continue
            elif label=='bicycle' and 1.1<speed<9.5 and abs(cos)<.79 and 1.24<l<2.3:
                kind='rider';h=max(1.65,h)
            elif label=='pedestrian' and .55<speed<2.2 and 1.58<h<2.1 and w<1.25:
                kind='walker'
            else:continue
            # Exclude foreground occlusion and nearby clutter at the projected bearing.
            others=np.delete(gt['gt_boxes'],i,axis=0)
            radius=np.hypot(others[:,0],others[:,1])
            angle=np.abs(np.angle(np.exp(1j*(np.arctan2(others[:,1],others[:,0])-np.arctan2(y,x)))))
            if np.any((radius<distance+1)&(angle<np.arctan2(.4*others[:,3]+.45*l,radius))):continue
            obj=dict(id='ref',motion='static',x=float(x),y=float(y),yaw=float(yaw),size=[float(l),float(w),float(h)])
            pool[kind].append((abs(distance-(8 if label=='vehicle' else 6)),row,obj))
    records=[]
    for kind,candidates in sorted(pool.items()):
        seen=set()
        for _,row,obj in sorted(candidates,key=lambda c:c[0])[:120]:
            if row['session'] in seen:continue
            scene=Scene(row['log'],row['index'])
            best=None
            for cam in ('CAM_F0','CAM_L0','CAM_R0'):
                view=json.loads((TASK/'data/staged'/row['sample_id']/(cam+'.json')).read_text())
                v={k:np.array(view[k]) for k in ('k','distortion','transforms','capture_us')}
                for k in ('transforms','capture_us'):v[k]=v[k][-1:]
                x0,y0,x1,y1=camera.regions_for_case(scene,{cam:v},[obj])[cam][0][0]
                if min(x0,y0,832-x1,480-y1)<13 or y1-y0<58 or x1-x0<27:continue
                if (x1-x0)/(y1-y0)>3.6:continue
                pad=28 if kind in ('walker','rider') else 20
                record=dict(file=view['files'][-1],camera=cam,
                            box=[max(0,x0-pad),max(0,y0-pad),min(832,x1+pad),min(480,y1+pad+5)],log=row['log'],
                            session=row['session'],token=row['token'],size=obj['size'])
                if best is None or abs(x0+x1-832)<best[0]:best=abs(x0+x1-832),record
            if best is None:continue
            record=best[1]
            with Image.open(record['file']) as im:
                rect=np.rint(np.array(record['box'])*np.array([im.width/832,im.height/480]*2)).astype(int)
                crop=im.crop(tuple(rect)).convert('RGB')
            pixels=np.asarray(crop,dtype=float)
            if pixels.std()<28 or np.mean(np.abs(np.diff(pixels,axis=0)))<2:continue
            key=f'{kind}_{len(seen)}'
            path=out/(key+'.png')
            crop.save(path)
            seen.add(row['session'])
            records.append(dict(record,id=key,kind=kind,sha256=camera.sha(path),path=str(path)))
            if len(seen)>=4:break
        print(kind,len(candidates),len(seen),flush=True)
    save_json(out/'crops.json',records)
    from PIL import ImageDraw
    check=Image.new('RGB',(4*180,155*((len(records)+3)//4)),'#ddd')
    for j,r in enumerate(records):
        image=Image.open(r['path']);image.thumbnail((177,132))
        x=j%4*180;y=j//4*155
        check.paste(image,(x,y));ImageDraw.Draw(check).text((x+4,y+133),r['id'],fill='black')
    check.save(out/'review.jpg',quality=91)


if __name__=='__main__':main()
