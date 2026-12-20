"""Draw paired 95% intervals directly from the released tables."""
import json
from pathlib import Path
dst=Path(__file__).resolve().parents[1]
def read(n):
    return json.loads((dst/'data'/f'{n}.json').read_text())
def draw():
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="970" height="550" viewBox="0 0 970 550" font-family="sans-serif" fill="#182c42">','<rect width="970" height="550" rx="12" fill="#f8fafc"/>']
    def label(x,y,s,size=15,w=400,fill='#182c42'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}">{s}</text>')
    x=lambda v: 336+v*68
    def row(y,s,v):
        a,lo,hi=v
        color='#087f75' if lo>0 else '#5c7194'
        label(28,y+5,s)
        lines.append(f'<path d="M{x(lo)} {y} H{x(hi)}" stroke="{color}" stroke-width="4" stroke-linecap="round"/><circle cx="{x(a)}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>')
        label(718,y+5,f'{a:+.2f}   [{lo:.2f}, {hi:.2f}]',15,500,color)
    label(26,32,'课题一　单轨 PDMS 与原首选之差',19,700)
    label(717,31,'配对差与 95% 区间',15,600)
    for y,b in [(43,267),(361,514)]:
        for i in range(-1,6):
            lines.append(f'<path d="M{x(i)} {y} V{b}" stroke="{("#778899" if i==0 else "#dfe6ee")}" stroke-dasharray="4 3"/>')
            label(x(i)-5,b+18,str(i),13)
    s=read('single')['comparisons']
    for i,k in enumerate(['FullR','FullFP','H2','V1','V2','V3']):
        row(65+36*i,k,s[k+'-D0']['delta']['S'])
    label(26,324,'课题二　16 次引导探索相对普通前三的换键 R 差值',19,700)
    label(26,347,'已观察预算内反馈，推荐后再用独立噪声评估。',14)
    for i,(k,s) in enumerate([('D0','全量 D0'),('neg','打乱配对'),('High','高分组'),('MF','ManeuverFlow-TF')]):
        d=read(k+'-discovery')
        row(383+37*i,s,d.get('panels',{}).get('D0',d)['16']['deltas']['top3']['gain_R'])
    return '\n'.join(lines+['</svg>',''])
if __name__=='__main__':(dst/'paired.svg').write_text(draw())
