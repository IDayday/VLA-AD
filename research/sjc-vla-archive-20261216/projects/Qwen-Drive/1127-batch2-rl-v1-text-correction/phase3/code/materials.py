from base import *
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from functools import lru_cache
import numpy as np
import pickle,lzma
from evidence import cameras,plot
from nav_input import load_scene,load_frames
from scoring import Scoring
from policy import yaw_from_quaternion

@lru_cache(maxsize=1)
def engine():
    return Scoring()

def logged(c):
    q=c['query']; i=q['frame_index']
    frames=load_frames(q['raw_path'])[i:i+9]
    if len(frames)!=9 or not all(b['sample_prev']==a['token'] for a,b in zip(frames,frames[1:])): return None
    if not np.all(np.abs(np.diff([f['timestamp'] for f in frames])-500000)<25000):return None
    if not np.allclose(frames[0]['lidar2ego'],np.eye(4)):return None
    xy=np.asarray([f['ego2global_translation'][:2] for f in frames])
    yaw=np.unwrap([yaw_from_quaternion(*f['ego2global_rotation']) for f in frames])
    a,b=np.cos(yaw[0]),np.sin(yaw[0])
    return np.column_stack(((xy-xy[0])@np.array([[a,-b],[b,a]]),yaw-yaw[0]))[1:]

def planner(c):
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    with lzma.open(c['scoring']['cache_v1'],'rb') as f: cache=pickle.load(f)
    ego=cache.ego_state
    v=get_trajectory_as_array(cache.trajectory,TrajectorySampling(num_poses=8,interval_length=0.5),ego.time_point)
    h=ego.rear_axle.heading; a,b=np.cos(h),np.sin(h)
    return np.column_stack(((v[1:,:2]-[ego.rear_axle.x,ego.rear_axle.y])@np.array([[a,-b],[b,a]]),
                            (v[1:,2]-h+np.pi)%(2*np.pi)-np.pi))

def prepare(token):
    dest=WORK3/'evidence'/token
    if (dest/'ready.json').is_file():return
    c=case(token); model=engine(); old_path=OLD/'evidence'/token/'scene.json'
    source=original(c); visible,idx=load_scene(c['query'])
    assert idx==source['input']
    if old_path.exists():
        e=read(old_path); images=old_path.parent
    else:
        images=dest; cameras(source,images)
        e={"assistant_text":source['assistant_text'],"reasoning":source['reasoning'],"input":idx,"ego_history":visible.history.tolist(),"ego_velocity":visible.history_velocity.tolist(),"ego_acceleration":visible.history_acceleration.tolist()}
    trajectories={}
    for s in SEEDS:
        r=original(c,s)
        obs=model(c,r['submitted_trajectory'],diagnose=True)
        assert obs['metrics']==c['scores'][str(s)] and r['assistant_text']==source['assistant_text']
        trajectories[str(s)]={**obs,"submitted_trajectory":r['submitted_trajectory'],"native_trajectory":r['native_trajectory']}
    worst=min(SEEDS,key=lambda s:(c['scores'][str(s)]['score'],s!=MAIN_SEED))
    plot(trajectories[str(worst)],e['ego_history'],dest/'trajectory-worst.png')
    refs={}
    for name,builder in [('logged',logged),('pdm',planner)]:
        plan=builder(c)
        if plan is None:continue
        result=model(c,plan,diagnose=True)
        refs[name]={"metrics":result['metrics'],"poses":result['simulated_poses'],"submitted":plan.tolist()}
        if result['metrics']['score']>=.7 and all(result['metrics'][k]==1 for k in ('no_at_fault_collisions','drivable_area_compliance')):break
    write(dest/'ready.json',{"token":token,"image_dir":str(images),"reasoning":e['reasoning'],"assistant_text":source['assistant_text'],"input":idx,
          "ego_history":e['ego_history'],"ego_velocity":e['ego_velocity'],"ego_acceleration":e['ego_acceleration'],
          "scores":c['scores'],"worst_seed":worst,"trajectories":trajectories,"training_references":refs})

if __name__=='__main__':
    # Start all reviewers' slices early.
    from itertools import zip_longest
    groups=[read(WORK3/'assignments'/f'{i}.json') for i in range(1,9)]
    historical=set(read(OLD/'population.json')['tokens'])
    order=[t for chunk in zip_longest(*groups) for t in chunk if t]
    order.sort(key=lambda t:t in historical)
    with ProcessPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(prepare,order)):
            if i%20==0:print(i+1,flush=True)
