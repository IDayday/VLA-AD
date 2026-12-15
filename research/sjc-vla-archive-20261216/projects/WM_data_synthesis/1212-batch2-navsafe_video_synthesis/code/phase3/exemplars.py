"""Pair the two previously reviewed inputs with the new labels, without additional inference."""
from common import *
from camera import input_rgb
from demo_receipt import probe
from PIL import Image
from html import escape
import subprocess,numpy as np,base64

def build():
    proof=read(ROOT/'existing-smoke/paired.json')
    selected={r['sample_id']:r for r in lines(ROOT/'formal/edits.jsonl') if r['sample_id'] in {p['id'] for p in proof}}
    result=[]
    for p in proof:
        key=p['id'];case=selected[key]
        folder=ROOT/'existing-smoke/rendered'/(key+'--CAM_F0')
        receipt=read(folder.with_suffix('.json'))
        if receipt['video_sha256']!=digest(folder.with_suffix('.mp4')):raise ValueError(key)
        source=read(TASK/'data/staged'/key/'CAM_F0.json')['files']
        name=case['event']['kind']
        filename=REC/(name+'-paired.mp4')
        if not filename.is_file():
            command=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1664x480','-r','8',
                '-i','-','-an','-threads','2','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(filename)]
            with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
                for i,file in enumerate(source):
                    with Image.open(folder/f'{i:02d}.png') as im:
                        process.stdin.write(np.hstack((np.asarray(input_rgb(file)),np.asarray(im.convert('RGB')))).tobytes())
                process.stdin.close()
                if process.wait():raise ValueError('Encoding error')
        video=probe(filename)
        if len(source)!=57 or video['width']!=1664:raise ValueError('Incomplete comparison')
        result.append(dict(id=key,code=name,file=filename.name,media=video,
            previous_m=p['previous']['length'],current_m=p['now']['length'],end=p['now']['end_speed']))
    save_json(REC/'exemplars.json',result)
    print('REVIEWED',[(r['code'],r['media']['duration']) for r in result])
def html():
    if not (REC/'exemplars.json').is_file():return ''
    blocks=['<article class="stats"><h2>两条已渲染样本的训练观察窗</h2><p>左边是原片，右边是世界模型编辑版。两条均复用先前已核验的前广角合成视频，重新求解了未来动作。视频止于决策时刻，未来 6.4 秒的动作见上方同类轨迹图。</p>']
    for r in read(REC/'exemplars.json'):
        b=REC/r['file']
        if digest(b)!=r['media']['sha256']:raise ValueError('Video changed')
        label={'R-3':'路边配送机器人','R-4':'路边犬只'}[r['code']]
        blocks.append(f'<details><summary style="cursor:pointer;padding:10px 0"><b>{r["code"]}　{label}</b>　旧轨迹 {r["previous_m"]:.2f} m，重算后 {r["current_m"]:.2f} m，末速 {r["end"]:.1f} m/s</summary>')
        blocks.append('<video controls muted playsinline preload="none" style="width:100%" src="data:video/mp4;base64,'+base64.b64encode(b.read_bytes()).decode('ascii')+'"></video></details>')
    return ''.join(blocks)+'</article>'
if __name__=='__main__':build()
