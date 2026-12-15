"""Standalone scientific comparison, accepted TEST values only; no new evaluation."""
from b19_common import *

def build(data):
    assert set(data)==set(BRANCHES)
    os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shutil
    reference=read(ROOT/'manifests/FROZEN_CORE_ORACLE_REFERENCE_V1.json')
    old=next(r for r in reference['rows'] if r['population']=='TEST')
    values=[('IL + frozen repair',old['Base_ePDMS'],reference['ordinary_TEST'],old['Oracle_ePDMS'])]
    for branch,label in [('SFT_H50','SFT + rebuilt repair'),('GRPO_H50','DiffGRPO + rebuilt repair')]:
        d=data[branch];assert d['status']=='PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
        row=next(r for r in d['rows'] if r['population']=='TEST')
        values.append((label,row['Base_ePDMS'],row['ordinary_ePDMS'],row['Oracle_ePDMS']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10.5,4.2))
    colors=['#758398','#2768bc','#c47b13'];labels=['Base','Selected repair','Oracle (privileged)'];markers=['o','o','D']
    for index,(name,base,ordinary,oracle) in enumerate(values):
        y=2-index;ax.plot([base,oracle],[y,y],color='#cbd5e1',lw=3,zorder=1)
        for col,val in enumerate([base,ordinary,oracle]):
            ax.scatter(val,y,s=75,color=colors[col],marker=markers[col],label=labels[col] if index==0 else None,zorder=3)
            ax.text(val,y+.13,f'{val:.4f}',ha='center',va='bottom',color=colors[col],fontsize=10)
    ax.set_yticks([2,1,0],[r[0] for r in values]);ax.set_xlim(85,96);ax.set_ylim(-.45,2.65)
    ax.set_xticks(range(85,97));ax.grid(axis='x',color='#e4e9ef',lw=.7);ax.set_axisbelow(True)
    ax.set_xlabel('TEST ePDMS (%) — mean over S0–S4; expanded axis 85–96')
    ax.set_title('Post-training and representation repair: fixed-recipe comparison',loc='left',pad=17,fontsize=13)
    ax.legend(loc='upper right',bbox_to_anchor=(1,1.02),frameon=False,ncol=3,fontsize=9)
    fig.tight_layout();folder=ROOT/'analysis/figures';folder.mkdir(parents=True,exist_ok=True)
    svg=folder/'test_recipe_comparison.svg';png=folder/'test_recipe_comparison.png'
    fig.savefig(svg,bbox_inches='tight');fig.savefig(png,dpi=220,bbox_inches='tight');plt.close(fig)
    assets=W/'doc/work-output/1110-posttrained_base_repair_workflow_batch19/assets';assets.mkdir(parents=True,exist_ok=True)
    shutil.copy2(svg,assets/svg.name)
    save(ROOT/'resources/TEST_FIGURE_BUILD_V1.json',dict(status='BUILT_B19_ACCEPTED_TEST_SCIENTIFIC_FIGURE',
         values=values,svg=ref(svg),png=ref(png),report_asset=ref(assets/svg.name),single_training_seed=20261027,
         Oracle_is_privileged=True,axis_explicitly_expanded=True,no_new_experiments=True),replace=True)
    return [ref(assets/svg.name)]
