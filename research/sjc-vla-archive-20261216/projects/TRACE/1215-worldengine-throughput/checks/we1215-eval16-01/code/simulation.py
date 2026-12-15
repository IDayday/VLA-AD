"""SimEngine owns exactly one environment per lane. No device contexts in CPU lanes."""
import os,time,random,pickle,traceback
from pathlib import Path
import numpy as np
import drive
def warm():
    import torch,cv2
    torch.set_num_threads(1); cv2.setNumThreads(1)
    from worldengine.envs.build_env import build_env
    from worldengine.manager import render_manager
    from worldengine.manager.data_manager import DataManager
    import lanes
    if not os.environ.get("WE_DISABLE_INDEX"):lanes.install(bool(os.environ.get("WE_CHECK_INDEX")))
    # RenderManager still computes all dynamic states. The image sink lives on the card.
    render_manager.instantiate=lambda cfg:Proxy()
    # Terminal state is scored by MetricManager. No model will request a sensor for it.
    sensor=render_manager.RenderManager.get_observations
    def active(manager):
        if manager.engine.episode_step==terminal:return {}
        return sensor(manager)
    render_manager.RenderManager.get_observations=active
    original=DataManager._get_current_frame_data
    def frame(self):
        index=self.engine.episode_step
        src=list(self.engine.current_scene['metadata']['openscene_data_infos_dict'].values())[index]
        cameras=src['cams'];src['cams']={}
        try:result=original(self)
        finally:src['cams']=cameras
        result['cams']=cameras
        return result
    DataManager._get_current_frame_data=frame
    DataManager.save_data=lambda self:None

class Proxy:
    def reset(self,*args):pass
    def render(self,state):
        state['cameras']={k:v for k,v in state['cameras'].items() if k in cameras}
        link.send(('render',state))
        return {'ego2global':link.recv(),'cameras':{}}

def rollout(token,split,unit,steps,seed,out,native):
    import torch
    from worldengine.envs.build_env import build_env
    path=drive.ROOT/f'data/sim_engine/scenarios/original/{split}/chunks/{token}.pkl'
    scene,=pickle.loads(path.read_bytes()).values()
    scene['metadata']['digitaltwin_asset_id']=unit
    current=int(scene['metadata'].get('actual_past_timesteps',3))
    if current!=3 or scene['log_length']<steps+current+1:raise ValueError('history/steps')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    global terminal
    terminal=current+steps
    cfg=drive.setup(out,split,'NR',steps,seed,native)
    if native:Path(cfg.data_output_dir).mkdir(exist_ok=True,parents=True)
    link.send(('bind',scene['metadata']['digitaltwin_ego2globals']))
    env=build_env(cfg,'local',{scene['id']:scene})
    try:
        with torch.inference_mode():
            env.reset(seed=0)
            e=env.engine; ego=e.managers['agent_manager'].ego_agent; data=e.managers['data_manager']
            poses=[]
            for i in range(steps+current):
                if e.episode_step!=i:raise ValueError('frame discontinuity')
                poses.append([*ego.rear_vehicle.current_position[:2],float(ego.current_heading)])
                link.send(('frame',next(reversed(data.episode_data.values()))))
                if i<current:act=drive.replay(ego,i)
                else:
                    plan=link.recv()
                    act=drive.action(ego,np.asarray(plan,dtype=np.float64))
                _,_,done,truncated=env.step(act)
                if done or truncated:
                    if i!=steps+current-1:raise RuntimeError('early termination')
                    break
            if len(data.episode_data)!=steps+current:raise ValueError('missing frame')
            poses.append([*ego.rear_vehicle.current_position[:2],float(ego.current_heading)])
            return poses
    finally:env.close()
def loop(pipe):
    global link,cameras
    link=pipe
    while True:
        try:args=pipe.recv()
        except EOFError:return
        if not args:return
        cameras=args[-1]
        try:pipe.send(('done',rollout(*args[:-1])))
        except BaseException:
            pipe.send(('error',traceback.format_exc()))
            return
