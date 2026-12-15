"""Source-grouped representative SimScale pool, independent of historical failure/GT selection."""
from b13_common import *
BASE=ROOT/'stage5_synthetic_rl'
def main():
 import collections,numpy as np
 check_code();sim=W/'1021-simscale_rl_baseline';manifest=sim/'manifests/simscale.jsonl';meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');token_pop={meta['tokens'][i]:p for p in ['TRAIN','TUNE','TEST'] for i in meta['indices'][p]};groups=collections.defaultdict(list);excluded=collections.Counter();source_counts=collections.Counter();total=0
 token_log=dict(zip(meta['tokens'],meta['sessions']));hard=read(NV/'resources/NAVHARD_CASES.json');held_tokens={x['token'].split('-')[0] for x in hard['cases']};held_logs={Path(p).parts[-3] for x in hard['cases'] for p in x['images']}
 for line in manifest.open():
  row=json.loads(line);stem=Path(row['raw_path']).stem
  try:log,source,variant=stem.rsplit('-',2)
  except ValueError:excluded['unparseable_source']+=1;continue
  total+=1;pop=token_pop.get(source)
  if pop!='TRAIN':excluded['source_'+str(pop)]+=1;continue
  if source in held_tokens or token_log[source] in held_logs:excluded['navhard_source']+=1;continue
  row.update(source_token=source,source_log=token_log[source],filename_source_log=log,variant=variant);groups[source].append(row);source_counts[row['subset']]+=1
 assert total==384660 and len(groups)>1000
 train_sources=[];held_sources=[]
 for source in sorted(groups,key=lambda s:hashlib.sha256(('b13-syn-source-order|'+s).encode()).hexdigest()):
  (held_sources if int(hashlib.sha256(('b13-syn-holdout|'+source).encode()).hexdigest()[:8],16)%10==0 else train_sources).append(source)
 def select(sources,n):
  variants={s:sorted(groups[s],key=lambda x:hashlib.sha256(('b13-syn-variant|'+x['sample_id']).encode()).hexdigest()) for s in sources};chosen=[];level=0
  while len(chosen)<n:
   before=len(chosen)
   for source in sources:
    if len(variants[source])>level:chosen.append(variants[source][level])
    if len(chosen)==n:break
   if len(chosen)==before:break
   level+=1
  return chosen
 train=select(train_sources,32768);held=select(held_sources,2048);assert len(train)==32768 and set(x['source_token'] for x in train).isdisjoint(x['source_token'] for x in held)
 population=collections.Counter(x['subset'] for x in train);source_ref=ref(manifest)
 out=BASE/'resources/source_v2'
 atomic(out/'DATA32.json',dict(status='READY_B13_SYN_RL_REPRESENTATIVE_SOURCE_GROUPED',time=stamp(),seed=20261113,manifest=source_ref,TRAIN=train,SYN_HELD=held,selected=len(train),independent_sources=len({x['source_token'] for x in train}),held_sources=len({x['source_token'] for x in held}),selection='source-uniform rounds; deterministic variant ordering; no Base/GT-quality selection',all_sources_in_real_TRAIN=True,real_TUNE_TEST_source_overlap=0,NAVHARD_known_source_overlap=0,synthetic_training_holdout_source_overlap=0),True)
 atomic(out/'SYN_RL_DATA_AUDIT.json',dict(status='B13_SYN_RL_SOURCE_FILTER_AND_SAMPLING_AUDIT',time=stamp(),manifest=source_ref,full_pool=total,admissible_sources=len(groups),admissible_variants=sum(map(len,groups.values())),excluded=dict(excluded),admissible_subsets=dict(source_counts),selected_subsets=dict(population),selected=len(train),selected_independent_sources=len({x['source_token'] for x in train}),failure_only=False,GT_qualified_only=False,no_original_shared_cache_writes=True,raw_prefix_gate_required=True,old_raw_vs_cached_mismatch_known=True,navhard_known_token_and_image_log_exclusion=ref(NV/'resources/NAVHARD_CASES.json'),formal_training_not_released=True),True)
 print('B13_SYN_DATA_PREPARED',len(train),'sources',len({x['source_token'] for x in train}),'excluded',dict(excluded),flush=True)
if __name__=='__main__':main()
