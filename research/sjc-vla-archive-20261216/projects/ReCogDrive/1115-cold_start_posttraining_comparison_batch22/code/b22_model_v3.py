"""Native GPU graph unchanged; overlap one CPU anchor simulation with rollout."""
from b22_model_v2 import Model as ParentModel,CandidateBundle,Reader,digest

class PreparedPool:
    def __init__(self,model,pool):self.model=model;self.pool=pool
    def submit(self,unused,job):
        from b22_reward_shared_anchors_v1 import score_prepared
        model=self.model;needed={job['row']['global_index'],job['previous'],job['following']}-{None}
        prepared={}
        for i in needed:
            if i not in model.anchor_results:
                result=model.anchor_futures[i].result(timeout=1800)
                assert result['snapshot']==model.snapshot and result['index']==i
                model.anchor_results[i]=result
            prepared[i]=model.anchor_results[i]['record']
        model.context_statistics['shared_anchor_CPU_seconds']=sum(r['CPU_seconds'] for r in model.anchor_results.values())
        context={k:v for k,v in job.items() if k not in ['anchors','trajectories']}
        return CandidateBundle([self.pool.submit(score_prepared,dict(context,prepared=prepared,trajectories=[p])) for p in job['trajectories']])

class Model(ParentModel):
    def __init__(self,cfg,reader,reward_pool=None):
        super().__init__(cfg,reader,reward_pool);self.raw_pool=reward_pool
        if cfg['kind']=='GRPO':self.pool=PreparedPool(self,reward_pool)
        self.manifest['CPU_anchors_simulated_once_per_local_update']=cfg['kind']=='GRPO'
        self.manifest['CPU_anchor_simulation_may_repeat_across_reward_processes_and_is_measured']=False
    def prepare_context(self,ids,update,snapshot_key):
        super().prepare_context(ids,update,snapshot_key)
        if self.cfg['kind']!='GRPO':return
        from b22_reward_shared_anchors_v1 import prepare_anchor
        self.anchor_results={}
        self.anchor_futures={i:self.raw_pool.submit(prepare_anchor,dict(value,snapshot=self.snapshot)) for i,value in self.context.items()}
        self.context_statistics['CPU_unique_anchor_jobs']=len(self.anchor_futures)
