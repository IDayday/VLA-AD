"""Unchanged native GPU loss; independent CPU candidate simulation in parallel."""
from b22_model_v1 import Model as OriginalModel,Reader,digest

class CandidateBundle:
    def __init__(self,futures):self.futures=futures
    def result(self,timeout):
        rows=[f.result(timeout=timeout) for f in self.futures]
        out=dict(rows[0]);out['rewards']=[v for row in rows for v in row['rewards']]
        out['components']=[v for row in rows for v in row['components']]
        out['CPU_seconds']=sum(row['CPU_seconds'] for row in rows)
        out['wall_seconds']=max(row['wall_seconds'] for row in rows)
        out['parallel_candidate_jobs']=len(rows)
        return out

class ParallelCandidates:
    def __init__(self,pool):self.pool=pool
    def submit(self,fn,job):
        return CandidateBundle([self.pool.submit(fn,dict(job,trajectories=[trajectory])) for trajectory in job['trajectories']])

class Model(OriginalModel):
    def __init__(self,cfg,reader,reward_pool=None):
        super().__init__(cfg,reader,ParallelCandidates(reward_pool) if reward_pool is not None else None)
        self.manifest['CPU_reward_candidates_independently_parallel']=cfg['kind']=='GRPO'
        self.manifest['CPU_anchor_simulation_may_repeat_across_reward_processes_and_is_measured']=True
