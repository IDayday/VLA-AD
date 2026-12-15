from dr_common import *
def main():
 setup('plot',1);import numpy as np,matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 a=read(ROOT/'analysis/COMPLETE.json');out=ROOT/'analysis/figures';out.mkdir(parents=True,exist_ok=True);refs=[]
 for pop in ['TEST','FULL_TRAIN']:
  v=a['populations'][pop];fig,ax=plt.subplots(figsize=(15,4.5));x=np.arange(64);ax.bar(x-.2,np.array(v['actual']['frequencies'])*100,.4,label='Actual scorer',color='#177b78');ax.bar(x+.2,np.array(v['oracle_fractional']['frequencies'])*100,.4,label='Oracle, split ties',color='#d18a28');ax.set(xlabel='Official trajectory query ID',ylabel='Share of scene selections (%)',title=pop+' | Actual selection and tie-adjusted oracle');ax.set_xticks(np.arange(0,64,4));ax.legend();ax.spines[['top','right']].set_visible(False);fig.tight_layout();p=out/(pop+'_candidate_frequency.png');assert not p.exists();fig.savefig(p,dpi=170);plt.close(fig);refs.append(ref(p))
  fig,ax=plt.subplots(figsize=(8,4.8))
  for key,label in [('actual','Actual scorer'),('oracle_first','Oracle, first argmax'),('oracle_fractional','Oracle, split ties'),('unique_best','Oracle, unique winners only')]:
   freq=np.sort(v[key]['frequencies'])[::-1];ax.plot(np.arange(1,65),np.cumsum(freq)*100,label=label)
  ax.plot(np.arange(1,65),np.arange(1,65)/64*100,'--',color='#8998a0',label='Uniform');ax.set(xlabel='Most frequently used query IDs (count)',ylabel='Cumulative selection share (%)',title=pop+' | Concentration under different tie rules',xlim=(1,64),ylim=(0,102));ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout();p=out/(pop+'_cumulative_selection.png');assert not p.exists();fig.savefig(p,dpi=170);plt.close(fig);refs.append(ref(p))
 with np.load(a['populations']['TEST']['matrix']['path']) as z:m=z['actual_to_fractional_oracle']
 fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(np.log1p(m),cmap='YlGnBu',origin='upper');fig.colorbar(im,ax=ax,label='log(1 + scene weight)');ax.set(xlabel='Tie-adjusted oracle query ID',ylabel='Actual selected query ID',title='TEST | Actual selection versus oracle');fig.tight_layout();p=out/'TEST_selection_matrix.png';assert not p.exists();fig.savefig(p,dpi=170);plt.close(fig);refs.append(ref(p))
 atomic(ROOT/'analysis/PLOTS_COMPLETE.json',dict(status='PASS_DR1_STANDALONE_PLOTS',time=stamp(),figures=refs,source=ref(__file__)),True);print('PLOTS_PASS',len(refs),flush=True)
if __name__=='__main__':main()
