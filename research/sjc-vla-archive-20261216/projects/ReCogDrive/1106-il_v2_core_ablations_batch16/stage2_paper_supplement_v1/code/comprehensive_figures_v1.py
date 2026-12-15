"""Standalone, data-backed figures for the integrated ablation report."""
from pathlib import Path
import os
import numpy as np

def build(data,out):
    cache=Path(out).parent/'matplotlib_cache';cache.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(cache.resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','axes.facecolor':'white','savefig.bbox':'tight'})
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    models=data['models'];main=data['main'];core=main['metrics']['TEST'];files=[]
    def save(fig,name,title):
        fig.savefig(out/(name+'.png'),dpi=170);fig.savefig(out/(name+'.svg'))
        plt.close(fig);files.append(dict(name=name,title=title,path=str(out/(name+'.png'))))
    def chosen(group):return [m for m in models if m['group']==group]
    colors=['#356785','#5b9276','#bb8067']
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,group,title in zip(axes,['A1_SHUFFLE','A3_RANDOM_GROUP','A4_RANDOM384'],['Cross-session pairs','Random groups','Independent random 384D biases']):
        rows=chosen(group);ys=np.array([m['metrics']['TEST']-core for m in rows]);xs=np.arange(len(rows))
        ax.axhline(0,color='#74879a',lw=1);ax.bar(xs,ys,color=colors[:len(rows)],width=.55)
        for x,y in zip(xs,ys):ax.text(x,y-.06,f'{y:+.3f}',ha='center',va='top',fontsize=9)
        ax.set_xticks(xs,[str(i+1) for i in xs]);ax.set_xlabel('Construction seed (all retained)');ax.set_title(title,fontsize=11)
    axes[0].set_ylim(min(m['metrics']['TEST']-core for m in models if m['group'] in ['A1_SHUFFLE','A3_RANDOM_GROUP','A4_RANDOM384'])-.26,.08)
    axes[0].set_ylabel('TEST ePDMS difference from frozen main');fig.tight_layout()
    save(fig,'front_structure','配对、分组与随机方向：三个构库种子全部保留')
    dims=sorted(chosen('A2_DIMENSION')+[main],key=lambda m:m['dimension'])
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,pop in zip(axes,['TRAIN','TEST']):
        xs=[m['dimension'] for m in dims]
        ax.plot(xs,[m['metrics'][pop] for m in dims],'o-',color=colors[0],label='Ordinary selection')
        ax.plot(xs,[m['Oracle'].get(pop,np.nan) for m in dims],'s--',color=colors[1],label='Joint fixed-scene Oracle')
        ax.set_xscale('log',base=2);ax.set_xticks(xs,[str(x) for x in xs],rotation=30)
        ax.set_xlabel('Intervention dimension');ax.set_ylabel('ePDMS');ax.set_title(pop);ax.legend(fontsize=8)
        ax.axvline(48,color='#b4bec8',lw=.8);ax.grid(axis='y',alpha=.18)
    fig.tight_layout();save(fig,'dimensions','维度对训练侧与测试侧的候选质量及兑现影响')
    fractions=[.25,.5,.75,1.];Ks=[4,8,32]
    ordinary=np.full((4,3),np.nan);oracles=np.full((4,3),np.nan)
    lookup={(m['fraction'],m['K']):m for m in chosen('DATA_K')}
    for m in chosen('A5_K')+[main]:
        if m.get('K') in Ks:lookup[1.,m['K']]=m
    for i,fraction in enumerate(fractions):
        for j,K in enumerate(Ks):
            m=lookup.get((fraction,K))
            if m:ordinary[i,j]=m['metrics']['TEST'];oracles[i,j]=m['Oracle'].get('TEST',np.nan)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,array,title in zip(axes,[ordinary,oracles],['Ordinary TEST','Joint Oracle TEST']):
        cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#edf0f3')
        valid=array[np.isfinite(array)];low=float(valid.min()) if len(valid) else 0.;high=float(valid.max()) if len(valid) else 1.
        image=ax.imshow(np.ma.masked_invalid(array),cmap=cmap,vmin=low-.02,vmax=max(high,low+.02),aspect='auto')
        for i in range(4):
            for j in range(3):ax.text(j,i,'pending' if not np.isfinite(array[i,j]) else f'{array[i,j]:.3f}',ha='center',va='center',fontsize=9,color='#142d43' if not np.isfinite(array[i,j]) or array[i,j]<(low+high)/2 else 'white')
        ax.set_xticks(range(3),[f'K{k}' for k in Ks]);ax.set_yticks(range(4),['25%','50%','75%','100%'])
        ax.set_ylabel('Pairs used for library fitting');ax.set_title(title);fig.colorbar(image,ax=ax,shrink=.75)
    fig.tight_layout();save(fig,'data_capacity','构库经验数量与专家容量；A/F训练人口始终保持不变')
    order=[('ACTUAL_FIXED','Repair G5, fixed S0'),('ACTUAL_NORMAL','Repair G5, current noise'),
           ('BASE_SAMPLING','Base33 G5, current noise'),('A6_DIRECT','Direct latent readout'),
           ('NATIVE_PREFIX3','Native G3 preview -> G5'),('DIRECT_A_DRIVING','A3 direct execution')]
    rows=[];labels=[]
    for group,label in order:
        take=[m for m in chosen(group) if m.get('seed') in [None,20261027]]
        for i,m in enumerate(take):rows.append(m);labels.append(label+(' / Base' if group=='DIRECT_A_DRIVING' and i==0 else ' / selected' if group=='DIRECT_A_DRIVING' else ''))
    fig,ax=plt.subplots(figsize=(10,max(3.2,.6*len(rows))))
    for i,m in enumerate(rows):
        y=m['metrics']['TEST']-core;ci=m.get('CI');color=colors[2] if m['group'] in ['ACTUAL_NORMAL','BASE_SAMPLING'] else colors[0]
        ax.scatter(y,i,color=color,s=45,zorder=3)
        if ci:ax.plot(ci,[i,i],color=color,lw=1.4)
        ax.annotate(f'{y:+.3f}',(y,i),xytext=(7,7),textcoords='offset points',fontsize=9)
    ax.axvline(0,color='#74879a',lw=1);ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis()
    ax.set_xlabel('TEST ePDMS difference; lines are paired session 95% intervals')
    ax.set_title('Candidate material and final driving policy');ax.grid(axis='x',alpha=.18)
    fig.tight_layout();save(fig,'selection_controls','材料与执行策略；逐次重选两组须与固定S0口径区分')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for ax,metric in zip(axes,['ordinary','oracle']):
        for width,color in zip([256,512],colors):
            rows=sorted([m for m in chosen('STRONG_K1') if m.get('seed')==20261027 and m['width']==width],key=lambda m:m['dose'])
            if rows:ax.plot([m['dose'] for m in rows],[m['metrics']['TEST'] if metric=='ordinary' else m['Oracle'].get('TEST',np.nan) for m in rows],'o-',label=f'MLP{width}',color=color)
        ax.axhline(core if metric=='ordinary' else main['Oracle']['TEST'],color='#74879a',ls='--',label='K32 frozen main')
        center=next(m for m in chosen('A5_K') if m['K']==1)
        ax.axhline(center['metrics']['TEST'] if metric=='ordinary' else center['Oracle']['TEST'],color='#b29268',ls=':',label='K1 fixed center')
        ax.set_xticks([1,1.5,2]);ax.set_xlabel('Intervention dose');ax.set_ylabel('TEST ePDMS')
        ax.set_title('Ordinary selection' if metric=='ordinary' else 'Own two-candidate joint Oracle');ax.legend(fontsize=8)
        if not chosen('STRONG_K1'):ax.text(.5,.72,'K1 conditional workflows pending',transform=ax.transAxes,ha='center',fontsize=10)
    fig.tight_layout();save(fig,'strong_K1','单个条件修复器的容量与力度，不将其误称固定方向')
    return files
