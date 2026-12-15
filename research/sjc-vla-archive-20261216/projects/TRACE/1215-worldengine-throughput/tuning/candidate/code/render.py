"""One MTGS owner per card. Stateless camera requests, one resident asset per slot."""
from types import SimpleNamespace
from multiprocessing.connection import Connection
from concurrent.futures import ThreadPoolExecutor
import time,sys,os,hashlib,pickle
import cv2,numpy as np, torch
from worldengine.engine.engine_utils import initialize_global_config
from worldengine.render.mtgs.mtgs import MTGSRenderEngine
from drive import setup

class Renderer(MTGSRenderEngine):
    @property
    def engine(self):
        return SimpleNamespace(managers={'scenario_manager':SimpleNamespace(current_scene=self.scene)})
    def update_gaussian_rgbs(self,camera_to_worlds):
        # Camera-local harmonic coefficients, with one validation sync per scene frame.
        parts=[]
        for token in self.node_types:
            model=self.gaussian_models[self.submodel_names[token]]
            parts.append(torch.stack([model.get_gaussian_rgbs(camera_to_worlds=c,timestamp=self.timestamp,device=self.device) for c in camera_to_worlds.split(1)]))
        colors=torch.cat(parts,dim=1)
        if not torch.isfinite(colors).all():raise ValueError('nonfinite SH coefficients')
        self.collected_gaussians['rgbs']=colors

    def bind(self,unit,calib):
        self.scene={'metadata':dict(digitaltwin_asset_id=unit,digitaltwin_ego2globals=calib)}
        self.reset(unit)
        from worldengine.render.mtgs.mtgs import VanillaModel
        for sub in self.gaussian_models.values():
            if type(sub) is VanillaModel:
                static=sub.get_global_gaussians()
                sub.get_global_gaussians=lambda *a,_cached=static,**k:_cached
        self.calib_hash=hashlib.sha256(np.asarray(calib).tobytes()).digest()
        self.sensor_id=None
    def frame(self,state,calib):
        if self.calib_hash!=calib[0]:
            self.scene['metadata']['digitaltwin_ego2globals']=calib[1]
            self.digitaltwin_agent2states=self.calibrate_agent_state()
            self.calib_hash=calib[0]
        sid=hashlib.sha256(pickle.dumps(state['cameras'],protocol=5)).digest()
        if sid!=self.sensor_id:self.sensor_caches=None
        self.sensor_id=sid
        # Equal timestamps in different rollouts do not imply identical dynamic states.
        self.timestamp=None
        if os.getenv('WE_NR_RGB')=='1':
            from rgb import render_rgb
            return render_rgb(self,state)
        return self.render(state)

def encode(img):
    ok,jpeg=cv2.imencode('.jpg',img)
    if not ok:raise ValueError('jpeg encode')
    return jpeg.tobytes()

def main(fd,split,seed,threads):
    if torch.cuda.device_count()!=1 or os.environ['CUDA_VISIBLE_DEVICES']!=os.environ['WE_CARD']:raise ValueError('bad renderer mask')
    print('Render binding',os.environ['WE_CARD'],torch.cuda.get_device_properties(0).uuid,flush=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1);torch.manual_seed(int(seed))
    from pathlib import Path
    cfg=setup(Path(os.environ["WE_WORK"]),split,'NR',8,int(seed),False)
    initialize_global_config(cfg)
    sock=Connection(int(fd))
    workers=ThreadPoolExecutor(int(threads))
    import quaternions
    assets={}; calibrations={}; graphs={}
    from numpy.core.multiarray import _reconstruct
    safe=[_reconstruct,np.ndarray,np.dtype]+[type(np.dtype(x)) for x in (np.float16,np.float32,np.float64,np.int16,np.int32,np.int64,np.bool_)]
    with torch.inference_mode(),torch.serialization.safe_globals(safe):
        sock.send('ready')
        while True:
            try:cmd,slot,lane,arg=sock.recv()
            except EOFError:return
            start=time.monotonic()
            if cmd=='bind':
                graphs[lane]=quaternions.fresh()
                quaternions.activate(graphs[lane])
                unit,calib=arg
                cold=slot not in assets or assets[slot].asset_manager.current_asset_id!=unit
                if cold:
                    assets.pop(slot,None)
                    assets[slot]=Renderer(**{k:v for k,v in cfg.renderer.items() if not k.startswith('_')})
                    assets[slot].bind(unit,calib)
                calibrations[lane]=(hashlib.sha256(np.asarray(calib).tobytes()).digest(),calib)
                sock.send((cold,time.monotonic()-start))
            else:
                quaternions.activate(graphs[lane])
                state,cams=arg
                out=assets[slot].frame(state,calibrations[lane])
                mid=time.monotonic()
                if os.getenv('WE_NR_RGB')=='1':
                    from rgb import encode_rgb
                    imgs=dict(zip(cams,workers.map(encode_rgb,[out['cameras'][c] for c in cams])))
                else:imgs=dict(zip(cams,workers.map(encode,[out['cameras'][cam]['image'] for cam in cams])))
                sock.send((out['ego2global'],imgs,mid-start,time.monotonic()-mid,torch.cuda.max_memory_reserved()))
if __name__=='__main__':main(*sys.argv[1:])
