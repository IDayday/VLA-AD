"""Read only the current scene geometry from the matching v2 evaluation cache."""
import json,pickle,lzma,sys
from pathlib import Path
import numpy as np
from select_cases import TASK,OLD
from common import inputs,scoring_paths,read
from shapely.geometry import Polygon,box
from concurrent.futures import ThreadPoolExecutor

def main():
    scoring_paths()
    evidence=read(TASK/'cases.json')
    c,f,m,policy,receipt,ev=inputs()
    cases=read(c['cases']['path'])['cases']
    pool=evidence['bank']+evidence['identity']+sum(evidence['cross'],[])
    target=TASK/'geometry';target.mkdir(exist_ok=True)
    def one(a):
        i=a['index'];case=cases[i];assert case['token']==a['token']
        dest=target/(a['token']+'.json')
        if dest.exists():return
        cache=pickle.loads(lzma.decompress(Path(case['cache']).read_bytes()))
        origin=cache.ego_state.rear_axle;ang=origin.heading
        rot=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
        def local(coords):return (np.array(coords)[:,:2]-[origin.x,origin.y])@rot
        clip=box(-30,-65,110,65);polys=[]
        for kind,geo in zip(cache.drivable_area_map._map_types,cache.drivable_area_map._geometries):
            if geo.geom_type!='Polygon':continue
            polygon=Polygon(local(geo.exterior.coords),[local(h.coords) for h in geo.interiors])
            if not polygon.is_valid:polygon=polygon.buffer(0)
            cut=polygon.intersection(clip).simplify(.035)
            for part in getattr(cut,'geoms',[cut]):
                if part.geom_type!='Polygon' or part.is_empty:continue
                polys.append(dict(kind=str(kind),exterior=np.round(part.exterior.coords,3).tolist(),holes=[np.round(h.coords,3).tolist() for h in part.interiors]))
        objects=[]
        for token in cache.observation[0].tokens:
            obj=cache.observation.unique_objects.get(token)
            if obj is None or obj.metadata.timestamp_us!=cache.ego_state.time_point.time_us:continue
            objects.append({'polygon':local(obj.box.geometry.exterior.coords).tolist()})
        data={'token':a['token'],'polygons':polys,'objects_t0':objects,'centerline':local(cache.centerline._linestring.coords).tolist(),'source_cache':case['cache']}
        assert polys
        dest.write_text(json.dumps(data,separators=(',',':')))
    with ThreadPoolExecutor(3) as pool_threads:list(pool_threads.map(one,pool))
    print('Map / observation geometry:',len(pool))
if __name__=='__main__':main()

