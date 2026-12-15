"""Read-only checkpoint qualification audit; never count GT coordinates as executable states."""
from b13_common import *
def main():
 check_code();result={}
 for scope in ['initial','A64']:
  root=RUN/'pairs/cases' if scope=='initial' else RUN/'pair_strengthening/A64_WARM/cases';ids=read(RUN/'pairs/CASES.json')['cases'] if scope=='initial' else read(RUN/'pair_strengthening/A64_WARM/CASES.json')['cases'];counts=dict(cases=0,qualified=0,any_qualified_checkpoint=0,missed_qualified_checkpoint=0,GT_own_above90=0);recovered=[]
  for case in ids:
   d=read(root/case['token']/'COMPLETE.json');counts['cases']+=1;counts['qualified']+=bool(d['high_quality_S0']);candidates=[]
   for capref in d['caps']:
    c=read(capref['path']);real=[v for v in c['scores'] if v['arm'].startswith('iteration')];assert len(real)==len(c['surrogate_losses'])
    for j,v in enumerate(real):
     if v['conditional_ePDMS']>90 and v['population_marginal_scaled']>0:candidates.append(dict(cap=c['cap'],index=j,score=v,cap_source=capref))
   counts['any_qualified_checkpoint']+=bool(candidates)
   if candidates and not d['high_quality_S0']:
    counts['missed_qualified_checkpoint']+=1;recovered.append(dict(token=case['token'],index=case['global_index'],candidate=max(candidates,key=lambda v:v['score']['selection_objective'])))
   best=read(d['best']['path']);gt=next(s for s in best['scores'] if s['arm']=='GT_reference_not_executable');counts['GT_own_above90']+=gt['conditional_ePDMS']>90
  result[scope]=dict(counts=counts,recoverable=recovered)
 atomic(RUN/'pair_strengthening/CHECKPOINT_QUALIFICATION_AUDIT.json',dict(status='PASS_B13_IL_ENDPOINT_QUALIFICATION_READONLY_AUDIT',time=stamp(),summary=result,not_new_optimization=True,not_all_recoveries_have_five_noise=True),True);print({k:v['counts'] for k,v in result.items()},flush=True)
if __name__=='__main__':main()
