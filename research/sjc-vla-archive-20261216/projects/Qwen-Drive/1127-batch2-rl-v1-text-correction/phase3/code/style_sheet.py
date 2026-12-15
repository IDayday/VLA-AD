from base import *
from PIL import Image,ImageDraw
def build():
    rows=[r for t,r in sorted(read(WORK3/'audit/current-passing.json').items()) if r['group']<=4]
    for i in range(0,len(rows),6):
        chunk=rows[i:i+6]; canvas=Image.new('RGB',(1440,len(chunk)*250),'white');painter=ImageDraw.Draw(canvas)
        for j,r in enumerate(chunk):
            t=r['token']; e=read(WORK3/'evidence'/t/'ready.json')
            for h,slot in enumerate((0,3)):
                with Image.open(Path(e['image_dir'])/f'camera-{slot}.jpg') as im:
                    canvas.paste(im.resize((720,152)),(720*h,250*j+19))
            painter.text((5,250*j+2),f'{t}   {e["input"]["navigation"]}   {-1.5} s (left panel), 0 s (right panel)',fill='black')
            painter.text((5,250*j+180),r['original'],fill='black')
            painter.text((5,250*j+207),r['corrected'],fill='black')
        dest=WORK3/'audit'/'style-media'/f'{i//6}.jpg'
        with atomic(dest) as tmp:canvas.save(tmp,format='JPEG',quality=87)
    print(len(rows))
if __name__=='__main__':build()
