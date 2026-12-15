"""Prepare only read-only nuPlan layer data before private CPU scorers fork.

The forkserver interpreter starts independently of all model and simulation processes.
No predicted states, proposals, future trajectories or per-episode scores are cached.
"""
import gc
import json
import os
import time
from pathlib import Path

def load():
    start=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('map preloader requires a CPU-only process')
    import score_stream
    score_stream.setup(int(os.environ['WE_SCORE_VERSION']))
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
    # The team deployment is local-only. Do not let nuPlan attempt a download.
    def offline(self,lock_file,rel_path,*args,**kwargs):
        raise FileNotFoundError(f'missing offline map layer: {rel_path}')
    GPKGMapsDB._safe_save_layer=offline
    root=os.environ['NUPLAN_MAPS_ROOT']
    version=os.environ['NUPLAN_MAP_VERSION']
    layers={}
    imported=time.monotonic()
    for city in json.loads(os.environ['WE_CITIES']):
        api=get_maps_api(root,version,city)
        api.initialize_all_layers()
        # Build spatial indices before fork to avoid a separate rebuild per worker.
        for layer in api._vector_map.values():
            if hasattr(layer,'sindex'):_=layer.sindex
        layers[city]=len(api._vector_map)
    gc.collect()
    gc.freeze()
    print('NR map preload', json.dumps(dict(pid=os.getpid(),layers=layers,imports=imported-start,
        maps=time.monotonic()-imported,threads=len(os.listdir('/proc/self/task')))),flush=True)
    return os.getpid()

if os.environ.get('WE_CITIES'):
    owner=load()
