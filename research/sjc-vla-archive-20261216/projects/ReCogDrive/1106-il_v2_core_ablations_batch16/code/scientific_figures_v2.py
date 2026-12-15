"""Standalone scientific plots of accepted NEW K32 controls, retaining every run."""
from pathlib import Path
import json,os,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
 os.environ['MPLCONFIGDIR']=str(R/'runtime/report_figures_v1');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'svg.fonttype':'none','pdf.fonttype':42})
 base=read(R/'resources/NEW_BASELINE.json');g=read(R/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V1.json');models=[]
 for m in g['models']:
  c=read(m['config']['path']);p=R/'accepted'/(c['name']+'.json');assert p.exists(),p;models.append(dict(m,result=read(p),receipt=ref(p)))
 assert len(models)==20
 out=R/'figures_lowdim_v2';out.mkdir(exist_ok=True);items=[]
 def save(fig,name):
  files=[]
  for ext in ['png','svg','pdf']:
   p=out/(name+'.'+ext);assert not p.exists();fig.savefig(p,dpi=230,bbox_inches='tight');files.append(ref(p))
  plt.close(fig);items.append(dict(name=name,files=files,intended_width_mm=178,minimum_font_pt=8))
 fig,axes=plt.subplots(1,3,figsize=(9,3.6),layout='constrained')
 for ax,kind,title in zip(axes,['A1_SHUFFLE','A3_RANDOM_GROUP','A4_RANDOM384'],['Cross-session shuffled pairs','Size-matched random groups','Independent 384D biases']):
  a=[x for x in models if x['kind']==kind]
  for j,m in enumerate(a):
   v=m['result']['population_metrics']['TEST']['ePDMS'];lo,hi=m['result']['TEST_session_paired_95pct'];diff=v-base['TEST'];ax.errorbar(j,diff,yerr=[[diff-lo],[hi-diff]],fmt='o',capsize=4,color='#397c93');ax.annotate(f'{v:.3f}',(j,diff),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
  ax.axhline(0,color='#66836f',ls='--');ax.set_xticks(range(3),['Bank 1','Bank 2','Bank 3']);ax.set_title(title);ax.set_ylabel('TEST ordinary minus NEW main / ePDMS');ax.grid(axis='y',alpha=.15)
 fig.suptitle('All three construction seeds; same training seed; session paired 95% CI',fontsize=11);save(fig,'frontend_all_banks_v1')
 dims=sorted([x for x in models if x['kind']=='A2_DIMENSION'],key=lambda x:x['dimension']);ks=sorted([x for x in models if x['kind']=='A5_K'],key=lambda x:x['K']);fb=read(base['feedback']['path']);bOracle=next(x['Oracle_ePDMS']for x in fb['rows']if x['population']=='TEST')
 fig,axes=plt.subplots(1,2,figsize=(7.2,3.7),layout='constrained')
 for ax,subset,key,bx,title in [(axes[0],dims,'dimension',48,'Intervention dimensions'),(axes[1],ks,'K',32,'Number of fixed experts')]:
  points=[(m[key],m['result']['population_metrics']['TEST']['ePDMS'],next(x['Oracle_ePDMS']for x in m['result']['Oracle']if x['population']=='TEST'))for m in subset]+[(bx,base['TEST'],bOracle)];points.sort();x,y,z=np.array(points).T;ax.plot(range(len(x)),y,'o-',color='#35798c',label='Ordinary');ax.plot(range(len(x)),z,'s--',color='#b98a40',label='Joint Oracle');ax.set_xticks(range(len(x)),[str(int(a))for a in x]);ax.set_xlabel('D'if key=='dimension'else'K (plus Base)');ax.set_ylabel('TEST ePDMS');ax.set_title(title);ax.legend();ax.grid(alpha=.15)
 save(fig,'dimension_and_K_coverage_vs_selection_v1')
 fig,axes=plt.subplots(1,2,figsize=(7.2,3.6),layout='constrained')
 for ax,pop in zip(axes,['TRAIN','TEST']):
  sub=[m for m in models if m['kind']=='A2_DIMENSION'];points=[(m['dimension'],m['result']['population_metrics'][pop]['ePDMS'],next(x['Oracle_ePDMS']for x in m['result']['Oracle']if x['population']==pop))for m in sub];b=read(Path(base['scorer']['path']).parent/f'evaluation/{pop}/COMPLETE.json')['ePDMS'];bo=next(x['Oracle_ePDMS']for x in fb['rows']if x['population']==pop);points.append((48,b,bo));points.sort();x,y,z=np.array(points).T;ax.plot(range(len(x)),y,'o-',label='Ordinary',color='#35798c');ax.plot(range(len(x)),z,'s--',label='Joint Oracle',color='#b98a40');ax.set_xticks(range(len(x)),[str(int(a))for a in x]);ax.set_title(pop);ax.set_xlabel('Intervention dimension');ax.set_ylabel('ePDMS');ax.legend();ax.grid(alpha=.15)
 save(fig,'dimension_TRAIN_TEST_joint_Oracle_and_ordinary_v1')
 fig,ax=plt.subplots(figsize=(7,4),layout='constrained');colors={'A1_SHUFFLE':'#b7694a','A3_RANDOM_GROUP':'#9473a2','A4_RANDOM384':'#8c9270','A2_DIMENSION':'#378a9a','A5_K':'#598568'}
 for kind,color in colors.items():
  a=[m for m in models if m['kind']==kind];ax.scatter([next(x['Oracle_ePDMS']for x in m['result']['Oracle']if x['population']=='TEST')for m in a],[m['result']['population_metrics']['TEST']['ePDMS']for m in a],c=color,label=kind,s=30)
 ax.scatter([bOracle],[base['TEST']],marker='*',s=150,c='#183a59',label='Frozen NEW main');ax.set_xlabel('TEST joint Oracle / ePDMS');ax.set_ylabel('TEST ordinary selection / ePDMS');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15);save(fig,'candidate_coverage_and_realized_quality_v1')
 (out/'COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE_B16_STANDALONE_SCIENTIFIC_FIGURES',figures=items,source_results=[m['receipt']for m in models],baseline=ref(R/'resources/NEW_BASELINE.json'),all_random_banks_retained=True,no_causal_claim_from_scatter=True),indent=2)+'\n');print('B16_SCIENTIFIC_FIGURES_DONE',len(items),flush=True)
if __name__=='__main__':main()
