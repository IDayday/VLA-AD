"""Prepare categorical reference crops and traffic sign artwork for VACE."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import camera
from geometry import Scene, save_json
from raw_sources import source_paths
from prepare_inputs import REFERENCE_FILES, TASK


def coco_reference(output):
    original=output/'coco-robot-source.jpg'
    if not original.is_file():
        return {}
    crop=(514,930,1377,1845)
    with Image.open(original) as image:
        image.crop(crop).convert('RGB').save(output/'coco-robot.jpg',quality=94)
    return dict(source='https://commons.wikimedia.org/wiki/File:Coco_delivery_robot_3.jpg',
                author='Mx. Granger',license='CC0-1.0',source_sha256=camera.sha(original),crop_xyxy=crop)


def sign(path, u_turn, right=False):
    image=Image.new('RGB',(480,480),'#efefef')
    draw=ImageDraw.Draw(image)
    draw.rounded_rectangle((35,35,445,445),radius=14,fill='white',outline='#222222',width=7)
    if u_turn:
        draw.arc((153,144,319,335),180,360,fill='black',width=26)
        draw.line([(305,239),(305,329)],fill='black',width=26)
        draw.line([(166,238),(166,303)],fill='black',width=26)
        draw.polygon([(130,275),(202,275),(166,336)],fill='black')
    else:
        stem=[(285,327),(285,232),(170,232)]
        head=[(199,186),(199,278),(133,232)]
        if right:
            stem=[(480-x,y) for x,y in stem]
            head=[(480-x,y) for x,y in head]
        draw.line(stem,fill='black',width=26,joint='curve')
        draw.polygon(head,fill='black')
    draw.ellipse((94,94,386,386),outline='#ba262e',width=26)
    draw.line(((143,142),(339,338)),fill='#ba262e',width=25)
    image.save(path)


def harvest_bike(output):
    paths=source_paths()
    source=[json.loads(line) for line in (TASK/'inputs/source-windows.jsonl').open()]
    options=[]
    seen=set()
    for row in source:
        if not row['nearby'].get('bicycle') or row['session'] in seen:
            continue
        scene=Scene(row['log'],row['index'])
        anns=scene.origin['anns']
        labelled=[i for i,n in enumerate(anns['gt_names']) if n=='bicycle']
        if not labelled:
            continue
        try:
            views=camera.camera_windows(scene,paths)
        except (OSError,ValueError,IndexError):
            continue
        for i in labelled:
            x,y,z,length,width,h,yaw=anns['gt_boxes'][i][:7]
            obj=dict(id='bicycle',motion='static',x=x,y=y,yaw=yaw,size=[length,width,max(1.45,h)])
            for cam in ('CAM_F0','CAM_L0','CAM_R0'):
                view=views[cam]
                latest=dict(view,capture_us=view['capture_us'][-1:],transforms=view['transforms'][-1:])
                x0,y0,x1,y1=camera.regions_for_case(scene,{cam:latest},[obj])[cam][0][0]
                if not (x0>16 and x1<816 and y0>15 and y1<466 and 44<y1-y0<235 and x1-x0>27):
                    continue
                raw=view['files'][-1]
                with Image.open(raw) as image:
                    scale_x=image.width/camera.WIDTH; scale_y=image.height/camera.HEIGHT
                    crop=image.crop((round((x0-6)*scale_x),round((y0-6)*scale_y),
                                     round((x1+6)*scale_x),round((y1+6)*scale_y))).convert('RGB')
                rank=float(y1-y0)
                record=dict(raw_frame=str(raw),token=row['token'],log=row['log'],camera=cam,
                            crop_xyxy=[x0-6,y0-6,x1+6,y1+6],normalized_frame=[832,480])
                options.append((rank,crop,record))
                seen.add(row['session'])
        if len(seen)>=12:
            break
    if not options:
        raise ValueError('Missing useful bicycle crop in the independent train pool')
    best=sorted(options,key=lambda result:-result[0])[:8]
    sheet=Image.new('RGB',(800,400),'#222222')
    draw=ImageDraw.Draw(sheet)
    for i,(_,image,record) in enumerate(best):
        image.save(output/f'bike-{i}.png')
        image.thumbnail((190,170))
        x=(i%4)*200; y=(i//4)*200
        sheet.paste(image,(x,y))
        draw.text((x+4,y+174),f'{i} {record["camera"]}',fill='white')
    sheet.save(output/'bike-review.jpg')
    save_json(output/'bike-candidates.json',[r for _,_,r in best])


def main():
    output=TASK/'inputs/references'; output.mkdir(exist_ok=True)
    coco=coco_reference(output)
    sign(output/'no_u_turn.png',True)
    sign(output/'no_left_turn.png',False)
    sign(output/'no_right_turn.png',False,right=True)
    harvest_bike(output)
    items={key:dict(path=str(path),caption=caption,sha256=camera.sha(path))
           for key,(path,caption) in REFERENCE_FILES.items() if path.is_file()}
    if coco:
        items['coco_robot'].update(coco)
    save_json(output/'manifest.json',items)


if __name__ == '__main__':
    main()
