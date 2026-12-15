"""Vectorised version of EdgeRoadNetwork's stable nearest-lane lookup."""
import numpy as np

class Index:
    def __init__(self,net):
        self.keys=list(net.graph)
        lanes=self.lanes=[x.lane for x in net.graph.values()]
        offsets=[]; prior=[]; dirs=[]; sides=[]; points=[]
        for lane in lanes:
            offsets.append(len(prior))
            distance=0
            for seg in lane.lane_segments:
                prior.append(distance)
                distance+=seg['length']
                dirs.append(seg['direction']);sides.append(seg['lateral_direction'])
                points.append(seg['start_point'])
        self.prior=np.array(prior); self.points=np.array(points)
        self.offsets=np.array(offsets)
        self.groups=np.repeat(np.arange(len(offsets)),np.diff(offsets+[len(prior)]))
        self.lengths=np.array([l.length for l in lanes])
        self.start=np.concatenate([l.lane_start_points for l in lanes])
        self.end=np.concatenate([l.lane_end_points for l in lanes])
        self.dirs=np.array(dirs);self.sides=np.array(sides)
    def find(self,pos,all_lanes):
        d=self.lanes[0].min_lineseg_dist(pos,self.start,self.end)
        if not np.isfinite(d).all():return None
        best=np.minimum.reduceat(d,self.offsets)
        # Exact first argmin in each segment group, including ties.
        selected=np.flatnonzero(d==best[self.groups])
        idx=selected[np.r_[True,np.diff(self.groups[selected])!=0]]
        x,y=(pos-self.points[idx]).T
        s=self.prior[idx]+(x*self.dirs[idx,0]+y*self.dirs[idx,1])
        r=x*self.sides[idx,0]+y*self.sides[idx,1]
        distances=np.abs(r)+np.maximum(s-self.lengths,0)+np.maximum(-s,0)
        if not np.isfinite(distances).all():return None
        def entry(i):return distances[i],self.keys[i],self.lanes[i]
        if all_lanes:return [entry(i) for i in np.argsort(distances,kind='stable')]
        return entry(np.argmin(distances))

def install(check=False):
    from worldengine.components.maps.road_networks.edge_road_network import EdgeRoadNetwork
    base=EdgeRoadNetwork.get_closest_lane_index
    def lookup(net,position,return_all=False):
        if not hasattr(net,'_index_nr'):
            net._index_nr=Index(net)
        result=net._index_nr.find(position,return_all)
        if result is None:return base(net,position,return_all)
        if check:
            expected=base(net,position,return_all)
            assert result==expected,(str(result)[:120],str(expected)[:120])
        return result
    EdgeRoadNetwork.get_closest_lane_index=lookup
