"""One NAVSIM version per CPU pool. Stream individual proposals, aggregate adjacent EC before filtering."""
from pathlib import Path
import time,os,sys,json,numpy as np

def setup(version):
    global api,settings,ver,work
    sys.path.insert(0,os.environ['WORLDENGINE_ROOT']+'/evaluation')
    import score as api
    ver=version
    work=Path(os.environ['WE_WORK'])/str(os.getpid())
    settings=api.setup(ver,work)
    if os.getenv("WE_BASE_SCORE")!="1":
        import score_fast
        score_fast.install(ver)
    api.load_frames=lambda frames:frames
    if ver==1:
        # Upstream v1 writes the freshly computed cache to disk only to read it straight back.
        from navsim.planning.metric_caching.metric_cache import MetricCache
        holder={}
        def dump(obj):holder['obj']=obj
        MetricCache.dump=dump
        api.read_cache=lambda unused:holder.pop('obj')

def score_one(window,track):
    t=time.monotonic()
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.common.dataclasses import Trajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    sampling,sim,scorer,traffic=settings
    now=window[3];episode=now['log_name']
    row=dict(kind='rollout',metadata=window,index=3,token=now['token'],episode=episode)
    cache=api.make_cache(row,ver,work,sampling)
    pred=Trajectory(np.asarray(track,dtype=np.float64),TrajectorySampling(num_poses=8,interval_length=.5))
    if ver==1:
        result=pdm_score(cache,pred,sampling,sim,scorer)
        r={k:float(getattr(result,k)) for k in ('score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound','comfort','driving_direction_compliance')}
    else:
        result,states=pdm_score(cache,pred,sampling,sim,scorer,traffic)
        if not np.isfinite(states).all():raise ValueError('invalid simulated states')
        r=dict(result.iloc[0].to_dict(),log_name=cache.log_name,start_time=cache.timepoint.time_s,frame_type=cache.scene_type,ego_simulated_states=states)
        r['frame_type']=int(r['frame_type'].value) if hasattr(r['frame_type'],'value') else int(r['frame_type'])
    return dict(r,token=episode+'|'+now['token']),time.monotonic()-t

def finish(results):
    if ver==1:return results
    from navsim.planning.script.run_pdm_score_one_stage import create_scene_aggregators,compute_final_scores
    frame=api.pd.DataFrame(results)
    pairs={b['token']:a['token'] for a,b in zip(results,results[1:]) if a['log_name']==b['log_name'] and 0<b['start_time']-a['start_time']<=.55}
    if pairs:frame=create_scene_aggregators(pairs,frame,settings[0])
    else:
        frame=frame.drop(columns=['ego_simulated_states'])
        frame['two_frame_extended_comfort']=np.nan
    df=compute_final_scores(frame)
    if not df.score.between(0,1).all():raise ValueError('invalid scores')
    return json.loads(df.to_json(orient='records',double_precision=15))
