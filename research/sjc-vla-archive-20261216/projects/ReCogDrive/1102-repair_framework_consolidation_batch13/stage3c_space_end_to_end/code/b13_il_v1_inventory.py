"""Only metadata coverage: reuse every old attempt, never replay or rescore GT states."""
from b13_common import *
BASE=ROOT/'stage4_il_v1'

def main():
 check_code();import numpy as np
 baseline=read(BASE/'base/COMPLETE.json');meta=read(NV/'resources/DATA.json');failed=np.load(baseline['failures']['path'])['indices'].tolist();train=set(meta['indices']['TRAIN']);assert set(failed)<=train;old=ROOT.parent/'1022-gt_assisted_representation_optimization/analysis/FINAL_SCENE_INDEX.json';historical=read(old);records={}
 for c in historical['cases']:
  if c['subset']!='exploration':continue
  path=Path(c['post_source']);assert path.exists();records.setdefault(c['token'],[]).append(dict(origin='original_RL_v1',metric='original_task_PDMS',source=ref(path),prior_attempt_exists=True,prior_qualified=bool(c['post_PDMS'][0]>90),prior_selected_scores=c['post_PDMS'],prior_Base_scores=c['Base_PDMS'],has_not_been_replayed_on_current_IL=True))
 for manifest,root in [(RUN/'pairs/CASES.json',RUN/'pairs/cases'),(RUN/'pair_coverage/MEAN5_OUTSIDE_S0/CASES.json',RUN/'pair_coverage/MEAN5_OUTSIDE_S0/cases')]:
  if not manifest.exists():continue
  for c in read(manifest)['cases']:
   path=root/c['token']/'COMPLETE.json';d=read(path);records.setdefault(c['token'],[]).append(dict(origin='official_IL_v2',metric='source_task_ePDMS',source=ref(path),prior_attempt_exists=True,prior_qualified=d['high_quality_S0'],S0_selection_source=d['best'],has_not_been_rescored_with_PDMS=True))
   warm=RUN/'pair_strengthening/A64_WARM/cases'/c['token']/'COMPLETE.json'
   if warm.exists():
    w=read(warm);records[c['token']].append(dict(origin='official_IL_v2_A64',metric='source_task_ePDMS',source=ref(warm),prior_attempt_exists=True,prior_qualified=w['high_quality_S0'],S0_selection_source=w['best'],has_not_been_rescored_with_PDMS=True))
 rows=[];missing=[];coverage={}
 for i in failed:
  case=dict(meta['rows'][i],population='TRAIN');prior=records.get(case['token'],[])
  for r in prior:coverage[r['origin']]=coverage.get(r['origin'],0)+1
  if not prior:missing.append(case)
  rows.append(dict(case=case,existing_optimization_records=prior,new_optimization_allowed=not bool(prior),historical_failure_counts_as_covered=True,current_IL_v1_quality_not_inferred_from_source_quality=True))
 assert len(rows)==baseline['TRAIN_S0_failures'];atomic(BASE/'pairs/REUSE_INVENTORY.json',dict(status='READY_B13_IL_V1_DIRECT_GT_REUSE_INVENTORY',time=stamp(),failures=len(failed),cases=rows,prior_record_covered=sum(bool(r['existing_optimization_records']) for r in rows),no_prior_record=len(missing),coverage_by_source=coverage,new_optimization_cases=missing,no_old_GT_reoptimization=True,no_old_GT_replay=True,no_old_GT_rescoring=True,source_RL_inventory=ref(old),baseline=ref(BASE/'base/COMPLETE.json'),status_is_coverage_not_new_current_IL_teacher_validation=True),True);print('IL_V1_DIRECT_REUSE_INVENTORY',len(rows),len(missing),coverage,flush=True)

if __name__=='__main__':main()
