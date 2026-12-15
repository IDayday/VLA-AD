"""Audit source pairing and physical/nav distributions without filtering failures."""
from b13_common import *
import concurrent.futures
BASE=ROOT/'stage5_synthetic_rl'
def main():
 check_code();import numpy as np
 d=read(BASE/'resources/source_v2/DATA32.json');long=read(BASE/'resources/LONG_DATA.json');meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');lookup={t:i for i,t in enumerate(meta['tokens'])};sourceids=np.array([lookup[r['source_token']] for r in d['TRAIN']]);assert set(sourceids)<=set(meta['indices']['TRAIN']);proof=read(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json');real=np.empty((115434,24),np.float32);seen=np.zeros(115434,bool)
 for path in proof['shards']:
  folder=Path(path);ids=np.load(folder/'indices.npy');a=np.load(folder/'aux.npy',mmap_mode='r');assert not seen[ids].any();real[ids]=a;seen[ids]=True
 assert seen.all()
 def aux(row):
  folder=BASE/'cache/raw_v2/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24];p=read(folder/'COMPLETE.json')['result']['path'];return np.load(p)['aux']
 with concurrent.futures.ThreadPoolExecutor(32) as pool:synthetic=np.stack(list(pool.map(aux,d['TRAIN'])))
 assert synthetic.shape==(32768,24) and np.isfinite(synthetic).all();natural=real[[r['real_index'] for r in long['REAL']]];matched=real[sourceids];domains={'real_natural':natural,'real_matched_sources':matched,'synthetic':synthetic};bins=np.array([0.,.5,2.,5.,10.,15.,25.,np.inf]);accbins=np.array([0.,.5,1.,2.,4.,8.,np.inf]);summary={};hist={}
 for name,a in domains.items():
  command=a[:,20:24];valid=(abs(command.sum(1)-1.)<1e-6)&np.isin(command,[0.,1.]).all(1);nav=np.where(valid,command.argmax(1),4);speed=np.linalg.norm(a[:,16:18],axis=1);acc=np.linalg.norm(a[:,18:20],axis=1);b=np.clip(np.searchsorted(bins,speed,side='right')-1,0,len(bins)-2);joint=np.bincount(nav*(len(bins)-1)+b,minlength=5*(len(bins)-1));hist[name]=joint/joint.sum();summary[name]=dict(scenes=len(a),navigation_counts=np.bincount(nav,minlength=5).tolist(),speed_histogram=np.histogram(speed,bins)[0].tolist(),speed_quantiles=np.percentile(speed,[0,10,25,50,75,90,99,100]).tolist(),acceleration_histogram=np.histogram(acc,accbins)[0].tolist(),aux_duplicate_command_equal=bool(np.array_equal(a[:,12:16],command)))
 diff=np.abs(synthetic-matched);paired=dict(maximum_per_channel=diff.max(0).tolist(),mean_per_channel=diff.mean(0).tolist(),exact_equal_fraction=float((diff.max(1)==0).mean()),nav_exact_equal_fraction=float((diff[:,20:24].max(1)==0).mean()));tv={name:float(abs(hist['synthetic']-hist[name]).sum()/2) for name in ['real_natural','real_matched_sources']};artifact=npz(BASE/'analysis/DATA_DISTRIBUTIONS.npz',synthetic_aux=synthetic,matched_source_real_aux=matched,natural_real_aux=natural,source_indices=sourceids)
 atomic(BASE/'analysis/DATA_DISTRIBUTION_AUDIT.json',dict(status='PASS_B13_RL_DATA_PAIRING_AND_COVERAGE_AUDIT',time=stamp(),summary=summary,paired_source_difference=paired,joint_navigation_speed_total_variation=tv,domain_feature_semantics='aux[12:16] command,16:18 velocity,18:20 acceleration,20:24 repeated command; history12',source_leakage_audit=ref(BASE/'resources/source_v2/SYN_RL_DATA_AUDIT.json'),result=artifact,not_a_proof_against_all_data_bias=True,calibration_review_needed=tv['real_natural']>.10),True);print('RL_DATA_AUDIT',tv,paired['exact_equal_fraction'],flush=True)
if __name__=='__main__':main()
