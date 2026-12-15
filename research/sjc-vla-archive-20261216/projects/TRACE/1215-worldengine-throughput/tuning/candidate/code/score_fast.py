"""Numerically identical CPU fast paths, local to a dedicated NAVSIM process."""
import gc, os
from types import SimpleNamespace
import numpy as np

def install(version):
    from navsim.planning.simulation.planner.pdm_planner import pdm_closed_planner
    from navsim.planning.metric_caching import metric_cache_processor as processor
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
    from navsim.planning.metric_caching.metric_caching_utils import normalize_angle
    import shapely
    # Import once, in parallel with the driver start, before the first request.
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    if version==2:
        from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    check=os.getenv('WE_AUDIT_CPU')=='1'
    # Avoid scanning all loaded modules and cached maps after every single proposal.
    calls=0
    def collect():
        nonlocal calls
        calls+=1
        if calls%16==0:return gc.collect()
        return gc.collect(0)
    pdm_closed_planner.gc=SimpleNamespace(collect=collect,disable=gc.disable)
    # The original interpolator computes the same 10 Hz abscissas, one call per sample.
    times=np.arange(51 if version==1 else 41,dtype=float)*.1
    class WindowInterpolator(processor.StateInterpolator):
        def interpolate(self,t):
            if not self.start_time<=t<=self.end_time:return None
            if self.start_time==self.end_time:return super().interpolate(t)
            if not hasattr(self,'cache'):
                x=times[(times>=self.start_time)&(times<=self.end_time)]
                values=self._interpolator(x)
                values[:,2]=normalize_angle(values[:,2])
                self.cache=dict(zip(x,values))
            v=self.cache.get(t)
            if v is None:return super().interpolate(t)
            if check:np.testing.assert_array_equal(v,super().interpolate(t))
            return v
    processor.StateInterpolator=WindowInterpolator
    orig=PDMObservation.update_detections_tracks
    def populate(self,detection_tracks,*args,**kwargs):
        boxes=[o.box for d in detection_tracks for o in d.tracked_objects if 'geometry' not in o.box.__dict__]
        if boxes:
            # Preserve nuPlan's FL,RL,RR,FR order and arithmetic, including heading+pi/2.
            x,y,h,l,w=np.asarray([(b.center.x,b.center.y,b.center.heading,b.half_length,b.half_width) for b in boxes],dtype=np.float64).T[:,:,None]
            lat=w*np.array([1,1,-1,-1])
            lon=l*np.array([1,-1,-1,1])
            xy=np.stack((x+(lat*np.cos(h+np.pi/2)+lon*np.cos(h)),
                         y+(lat*np.sin(h+np.pi/2)+lon*np.sin(h))),axis=2)
            for box,poly in zip(boxes,shapely.polygons(xy)):
                if check and box.geometry.wkb!=poly.wkb:raise ValueError('corner or precision change')
                box.__dict__['geometry']=poly
        return orig(self,detection_tracks,*args,**kwargs)
    if hasattr(shapely,'polygons'):PDMObservation.update_detections_tracks=populate
    # Repeated projections of the exact same stopped actor onto the same immutable line.
    from shapely.geometry import LineString,Point
    raw=LineString.project
    lines={}
    def project(line,point,normalized=False):
        if normalized or not isinstance(point,Point):return raw(line,point,normalized=normalized)
        key=id(line)
        if key not in lines:
            if len(lines)>=12:lines.clear()
            lines[key]=(line,{})
        memo=lines[key][1]
        k=point.wkb
        if k not in memo:
            if len(memo)>=2048:memo.clear()
            memo[k]=raw(line,point)
        return memo[k]
    LineString.project=project
