"""Exact per-scene memoization of candidate-independent official human scoring; no metric change."""
from b13_common import *
import copy,math
ORIGINAL_FINAL=None;EC_INDEX=None
class HumanMemo:
 def __init__(self,scorer):self.scorer=scorer;self.token=None;self.saved=None;self.hits=0;self.calls=0
 def __getattr__(self,name):return getattr(self.scorer,name)
 def begin(self,token):
  if token!=self.token:self.token=token;self.saved=None
 def score_proposals(self,states,*args,**kwargs):
  # The official human-filter branch alone calls one proposal without human history.
  # Candidate evaluation always contains [PDM reference, candidate], and is never cached.
  human=states.shape[0]==1 and len(args)==6 and not kwargs
  if human and self.saved is not None:self.hits+=1;return copy.deepcopy(self.saved)
  result=self.scorer.score_proposals(states,*args,**kwargs);self.calls+=1
  if human:self.saved=copy.deepcopy(result)
  return result
def fast_final(record,extended):
 import numpy as np
 metrics=np.asarray(record['weighted_metrics']);weights=np.asarray(record['weighted_metrics_array'])
 if metrics.dtype!=np.float64 or weights.dtype!=np.float64:return ORIGINAL_FINAL(record,extended)
 metrics=metrics.copy();weights=weights.copy()
 if math.isnan(extended):metrics[EC_INDEX]=0.;weights[EC_INDEX]=0.
 else:metrics[EC_INDEX]=extended
 # Same expression and reduction order as official compute_final_scores for one row.
 weighted_sum=(metrics*weights).sum();total=weights.sum();assert total>0;return float(record['multiplicative_metrics_prod']*(weighted_sum/total)*100.)
def initialize():
 import b13_v2_metric as metric
 metric.initialize()
 from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
 global ORIGINAL_FINAL,EC_INDEX
 ORIGINAL_FINAL=metric.final;EC_INDEX=WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT;metric.final=fast_final;metric.SCORER=HumanMemo(metric.SCORER)
def score_bundle(job):
 import b13_v2_metric as metric
 metric.SCORER.begin((job['case']['population'],job['case']['token']));return metric.score_bundle(job)
def gate():
 environment('v2_exact_score_memo_DSW','v2');check_code();import numpy as np
 import b13_v2_metric as metric
 from b13_il_feedback import BASE,root
 manifest=read(BASE/'CASES.json');jobs=[]
 for i in manifest['teacher32'][:4]:
  case=manifest['cases'][i];source=read(root(10,'real16')/'cases'/case['token']/'COMPLETE.json');z=np.load(source['arrays']['path']);plans=z['trajectories'];jobs.append(dict(case=case,records=[dict(arm=f'{l}:{k}',noise=n,trajectory=plans[l,k,n]) for l in range(3) for k in range(1,11) for n in range(5)]))
 metric.initialize();start=time.monotonic();reference=[metric.score_bundle(j) for j in jobs];native_seconds=time.monotonic()-start;initialize();start=time.monotonic();actual=[score_bundle(j) for j in jobs];fast_seconds=time.monotonic()-start;maximum=0.
 def compare(x,y):
  nonlocal maximum
  if isinstance(x,dict):
   assert set(x)==set(y)
   for k in x:compare(x[k],y[k])
  elif isinstance(x,list):
   assert len(x)==len(y)
   for a,b in zip(x,y):compare(a,b)
  elif isinstance(x,np.ndarray):
   assert x.dtype==y.dtype and x.shape==y.shape;error=float(abs(x-y).max()) if x.size else 0.;maximum=max(maximum,error);assert error<1e-10
  elif isinstance(x,(float,np.floating)):maximum=max(maximum,abs(float(x)-float(y)));assert abs(float(x)-float(y))<1e-10
  else:assert x==y
 compare(reference,actual);assert metric.SCORER.hits>=4*149
 atomic(RUN/'full_feedback/v1/EXACT_SCORE_MEMO_GATE.json',dict(status='PASS_B13_EXACT_V2_SCORER_MEMOIZATION',time=stamp(),scenes=4,actual_trajectories=600,maximum_error=maximum,native_seconds=native_seconds,memo_seconds=fast_seconds,speedup=native_seconds/fast_seconds,human_score_cache_hits=metric.SCORER.hits,candidate_scores_never_cached=True,published_metric_code_unchanged=True),True);print('V2_SCORE_MEMO_PASS',maximum,native_seconds,fast_seconds,flush=True)
if __name__=='__main__':gate()
