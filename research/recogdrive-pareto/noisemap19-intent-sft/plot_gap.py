"""Rebuild the synthetic figure: python -B plot_gap.py > synthetic_gap.svg"""
from bank_scan import demo


def svg():
    data = demo()
    x = lambda t: 106 + 838*t/99.
    y = lambda g: 447 - g*14800
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="562" viewBox="0 0 1030 562" role="img" aria-labelledby="title desc">',
                '<title id="title">三种终点间隔下，意图对去噪的帮助随时间步变化</title>',
                '<desc id="desc">二选一合成轨迹，意图的最优均方误差改善在第5、12、20步分别达峰。</desc>',
                '<rect width="1030" height="562" fill="#ffffff"/>',
                '<g font-family="Noto Sans CJK SC,Microsoft YaHei,Arial,sans-serif" fill="#193048">']
    def text(x,y,s,attr=''):
        elements.append(f'<text x="{x:.2f}" y="{y:.2f}" {attr}>{s}</text>')
    def line(x,y,a,b,col,dash="none",width=1):
        elements.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" stroke="{col}" stroke-dasharray="{dash}" stroke-width="{width}"/>')
    text(40,43,"意图对去噪的帮助，取决于两条轨迹有多接近",'font-size="26" font-weight="bold"')
    text(40,76,"合成算例  ·  纵轴为获知意图后每维最优噪声预测均方误差的降幅 G，越高代表可利用的信息越多",'font-size="16" fill="#455b70"')
    colors=["#166abb","#ba4616","#007b67"]
    for j,r in enumerate(data["rows"]):
        a=107+208*j
        line(a,108,a+33,108,colors[j],width=4)
        text(a+41,114,str(r['end_separation_m'])+' 米终点间距','font-size="16"')
    line(742,108,775,108,"#61748a","4 4",2)
    text(785,114,"五步 DDIM 取点",'font-size="16"')
    for k in range(5):
        g = k*.005
        line(x(0),y(g),x(99),y(g),"#dce4ed")
        text(94,y(g)+5,f"{g:.3f}",'text-anchor="end" font-size="15"')
    for t in [0,20,40,60,80,99]:
        if t!=99:
            line(x(t),139,x(t),447,"#91a4b8","4 4")
        text(x(t),472,str(t),'text-anchor="middle" font-size="16"')
    for r,c in zip(data["rows"],colors):
        coords=" ".join(f"{x(t):.2f},{y(g):.2f}" for t,g in enumerate(r["G"]))
        elements.append(f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="3.3" stroke-linejoin="round"/>')
        t=r["peak_t"]
        elements.append(f'<circle cx="{x(t):.2f}" cy="{y(r["G"][t]):.2f}" r="5" fill="{c}" stroke="white"/>')
        text(x(t),138,"t="+str(t), f'text-anchor="middle" fill="{c}" font-size="15" font-weight="bold"')
    text(525,504,"前向加噪时间步 t　　从左到右噪声增强",'text-anchor="middle" font-size="16"')
    text(40,540,"按 ReCogDrive 默认归一化与 100 步余弦日程计算。仅含两条等概率直线轨迹，未使用训练模型或驾驶日志。",'font-size="15" fill="#455b70"')
    return "\n".join(elements+["</g></svg>"])


if __name__ == "__main__":
    print(svg())
