"""Locate a scorer's tracked object in the actual four input-time camera frames."""
from PIL import Image, ImageDraw
from base import WORK3, read

def main():
    root=WORK3/'followup'
    for group in read(root/'object-assignments.json').values():
        for record in group:
            t=record['token']
            diag=read(WORK3/'ttc'/f'{t}.json')['tracks'][record['diagnostic_track']]
            canvas=Image.new('RGB',(1200,4*210),'white')
            for index, frame in enumerate(diag['history']):
                views=frame.get('camera_candidates') or {}
                if not views:continue
                def visibility(view):
                    u,v=view['projected_center_px']; w,h=view['image_size_px']
                    return min(u/w,v/h,1-u/w,1-v/h)
                name=max(views,key=lambda k:visibility(views[k])); view=views[name]
                with Image.open(view['image']) as img:
                    x,y=view['projected_center_px']; w,h=img.size
                    wide=img.resize((600,190))
                    cx=max(0,min(w-450,round(x-225)));cy=max(0,min(h-225,round(y-112)))
                    crop=img.crop((cx,cy,cx+450,cy+225)).resize((570,190))
                    dx=(x-cx)*570/450;dy=(y-cy)*190/225
                    draw=ImageDraw.Draw(crop);draw.ellipse((dx-11,dy-11,dx+11,dy+11),outline='yellow',width=2)
                    canvas.paste(wide,(0,210*index));canvas.paste(crop,(615,210*index))
                    ImageDraw.Draw(canvas).text((6,210*index+192),f'{name}  {frame["time_s"]:.2f}s   {record["diagnostic_track"]}', fill='black')
            dest=root/'objects'/f'{t}.jpg';dest.parent.mkdir(exist_ok=True)
            canvas.save(dest,quality=88)
if __name__=='__main__':main()
