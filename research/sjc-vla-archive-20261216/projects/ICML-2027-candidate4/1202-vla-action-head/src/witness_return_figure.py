"""Draw paired empirical return differences for pre-certified physical trajectories."""
import json
import os
from pathlib import Path
import numpy as np

TASK=Path(__file__).resolve().parents[1]
REPORT=TASK.parent/'doc/work-output/1202-vla-action-head'
FONT=Path('/mnt/workspace/latex-tools/texlive/2026/texmf-dist/fonts/opentype/public/fandol/FandolHei-Regular.otf')

def main():
    os.environ.setdefault('MPLCONFIGDIR',str(TASK/'runtime/report-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import PercentFormatter
    font=FontProperties(fname=FONT);plt.rcParams.update({'font.size':10,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    root=TASK/'runtime/witness-native-replay/all';meta=json.loads((root/'scenes.json').read_bytes());stats=json.loads((root/'complete.json').read_bytes())['protocols']
    with np.load(TASK/'results/physical-certificate-artifact/full/inputs.npz') as z:
        keys=z['tokens'].astype(str);yp,zp=z['witness_returns'],z['nearest_returns']
    order={r['token']:r for r in meta};fig,axes=plt.subplots(1,2,figsize=(9.4,3.3),sharey=True,layout='constrained')
    for col,v in enumerate(('v1','v2')):
        a=axes[col];mask=np.asarray([order[t]['protocols'][v]['certified'] for t in keys]);dy=(yp[:,0,col]-yp[:,1,col])[mask];dn=(zp[:,0,col]-zp[:,1,col])[mask];r=stats[v]['certified'];n=len(dy)
        if n!=r['scenes'] or abs(dy.mean()-r['R_minus_U_pp'])>1e-6:raise ValueError('ECDF population differs from the signed result')
        a.axvspan(-100,0,color='#f3e6e0',alpha=.65);a.axvline(0,color='#8a6b60',ls=':',lw=1.15)
        for values,color,label,style in [(dy,'#095754','真实轨迹重放','-'),(dn,'#af704a','执行各自最近邻','--')]:
            x=np.sort(values);a.step(np.r_[-100,x,100],np.r_[0,np.arange(1,n+1)/n,1],where='post',lw=2,color=color,ls=style,label=label)
        a.text(.03,.95,f'顺序相反 {r["native_win_tie_loss"][2]} 场',fontproperties=font,fontsize=9.5,transform=a.transAxes,va='top',color='#6d3830')
        a.set_title(f'{v}   {n} 个认证场景',fontproperties=font,fontsize=12,loc='left');a.set_xlabel('高分最近邻证书轨迹减低损失轨迹（分）',fontproperties=font,fontsize=9.5)
        a.set_xlim(-100,100);a.set_xticks([-100,-50,0,50,100]);a.set_ylim(0,1.04);a.grid(axis='y',color='#d6e2dc',lw=.65);a.set_axisbelow(True)
        a.yaxis.set_major_formatter(PercentFormatter(1,0));a.tick_params(colors='#364540');a.spines[['left','bottom']].set_color('#aabbb3')
    axes[0].set_ylabel('累计场景比例',fontproperties=font);axes[1].legend(prop=font,loc='lower right',frameon=False)
    fig.savefig(REPORT/'witness-native-return.svg',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main()
