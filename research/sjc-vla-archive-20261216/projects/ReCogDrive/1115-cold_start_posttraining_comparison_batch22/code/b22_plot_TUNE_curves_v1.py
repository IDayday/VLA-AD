"""Standalone research figure from accepted full-TUNE records and actual LR traces. No TEST."""
from b22_common_v1 import *
import csv,math

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ROOT/'analysis/figure_snapshots'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');folder.mkdir(parents=True,exist_ok=False)
    points=[];lrs=[];sources=[]
    for group in GROUPS:
        cfg=ROOT/'configs'/group/'FORMAL_V1.json'
        if not cfg.exists():continue
        per=read(cfg)['updates_per_epoch']
        for source in sorted((ROOT/'evaluation'/group).glob('FORMAL_U*_TUNE/official_v2/COMPLETE.json')):
            d=read(source);assert d['status']=='PASS_B22_FULL_OFFICIAL_V2_POLICY_SCORES' and d['population']=='TUNE' and d['scenes']==17475
            prediction=read(d['prediction']['path']);spec=read(prediction['spec']['path']);update=spec['update']
            assert d['weights']==spec['weights']
            points.append(dict(group=group,update=update,epoch=update/per,ePDMS=d['mean_ePDMS'],weights_SHA=d['weights']['sha256'],source=str(source)));sources.append(ref(source))
        for trace in sorted((ROOT/'runs'/group/'FORMAL_V1/formal/attempts').glob('*/rank00_UPDATES.jsonl')):
            last=None
            with trace.open() as stream:
                for raw in stream:
                    if not raw.endswith('\n'):break  # Atomic line not yet finished by the running trainer.
                    r=json.loads(raw);last=r
                    if r['update']%134==0 or r['update']==1:
                        lrs.append(dict(group=group,update=r['update'],epoch=r['update']/per,relative_LR=r['lr']/read(cfg)['initial_lr']))
            if last:lrs.append(dict(group=group,update=last['update'],epoch=last['update']/per,relative_LR=last['lr']/read(cfg)['initial_lr']))
    points.sort(key=lambda p:(p['group'],p['update']));assert points
    with (folder/'FULL_TUNE_POINTS.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    with (folder/'ACTUAL_LR_SAMPLES.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['group','update','epoch','relative_LR']);writer.writeheader();writer.writerows(sorted(lrs,key=lambda p:(p['group'],p['update'])))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,lr_ax)=plt.subplots(2,1,figsize=(9.5,6.5),sharex=True,gridspec_kw={'height_ratios':[2.5,1]})
    colors=['#1967a8','#5da585','#c75a26','#8d62a6'];labels=['SFT natural','SFT balanced','DiffGRPO natural','DiffGRPO balanced']
    for group,color,label in zip(GROUPS,colors,labels):
        rows=[r for r in points if r['group']==group]
        if rows:
            ax.scatter([r['epoch'] for r in rows],[r['ePDMS'] for r in rows],s=24,color=color,label=label,zorder=3)
            # Join only consecutive complete epochs; gaps remain visibly absent.
            for a,b in zip(rows,rows[1:]):
                if abs(b['epoch']-a['epoch']-1)<1e-8:ax.plot([a['epoch'],b['epoch']],[a['ePDMS'],b['ePDMS']],color=color,linewidth=1.2)
        actual={r['update']:r for r in lrs if r['group']==group}
        if actual:
            ordered=[actual[i] for i in sorted(actual)];lr_ax.plot([r['epoch'] for r in ordered],[r['relative_LR'] for r in ordered],color=color,label=label,linewidth=1.1)
    baseline=read(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')['scores']['TUNE'];reference=read(ROOT/'manifests/G1_REFERENCE_V1.json')
    refvalue=reference.get('scores',{}).get('TUNE',93.54501418475849)
    ax.axhline(baseline,color='#67717c',linestyle=':',linewidth=1.2,label='Original IL Base')
    ax.axhline(refvalue,color='#2b3343',linestyle='--',linewidth=1.2,label='G1 repair reference')
    ax.set_ylabel('Full TUNE ePDMS');ax.set_title('Full-validation observations during ongoing training',loc='left',weight='bold')
    ax.legend(loc='lower right',ncol=2,frameon=False,fontsize=8);ax.grid(alpha=.14)
    lr_ax.set_ylabel('LR / initial LR');lr_ax.set_xlabel('Nominal epoch (85,813 valid draws)');lr_ax.set_ylim(-.03,1.05);lr_ax.grid(alpha=.14)
    fig.text(.125,.01,'One training seed per route. Missing validation points are pending, not zero. No TEST data.',fontsize=8,color='#525c68')
    fig.tight_layout(rect=(0,.025,1,1));fig.savefig(folder/'TUNE_AND_ACTUAL_LR.svg');fig.savefig(folder/'TUNE_AND_ACTUAL_LR.png',dpi=180);plt.close(fig)
    save(folder/'COMPLETE.json',dict(status='PARTIAL_FULL_TUNE_AND_ACTUAL_LR_FIGURE_NOT_FINAL_SELECTION',time=stamp(),
        full_TUNE_points=len(points),sources=sources,TEST_read=False,no_missing_points_imputed=True,one_training_seed_not_multi_seed_uncertainty=True,
        actual_training_LR_not_planned_values=True,figure=ref(folder/'TUNE_AND_ACTUAL_LR.svg'),CSV=ref(folder/'FULL_TUNE_POINTS.csv')))
    save(ROOT/'resources/LATEST_CURVE_FIGURE.json',dict(time=stamp(),source=ref(folder/'COMPLETE.json')),replace=True)
    print('PARTIAL_FULL_TUNE_CURVES_WRITTEN',len(points),str(folder),flush=True)

if __name__=='__main__':main()
