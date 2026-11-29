"""Exploratory point-center registration on two scans, one temporal holdout.

Not a physical calibration or a source of training labels. Fixed data split,
sampling seed, robust loss and bounded search are recorded before fitting.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


ROOT=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
OUT=ROOT/'operations/hugsim_nuscenes_calibration_20261125'


def main():
    z=np.load(OUT/'LIDAR_GEOMETRY_ANALYSIS_CACHE.npz'); cloud=z['gaussian_global_xyz'];anchor=z['anchor'];dest=z['anchor_target'];base_r=z['rotation'];base_s=float(z['scale']);tree=cKDTree(cloud)
    rng=np.random.default_rng(20261125); fit_scans=[z['scan_130'],z['scan_144']]; holdout=z['scan_160']; train=np.concatenate([x[rng.choice(len(x),min(4000,len(x)),replace=False)] for x in fit_scans]);p=np.zeros(7)
    bounds=(np.array([-.175]*3+[-2.]*3+[-.3]),np.array([.175]*3+[2.]*3+[.3]))
    def components(params):return Rotation.from_rotvec(params[:3]).as_matrix()@base_r,base_s*np.exp(params[6]),dest+params[3:6]
    def target_to_cloud(points,params):
        r,s,t=components(params); return ((points-t)@r)/s+anchor
    def project(x,params):
        r,s,t=components(params);return s*((x-anchor)@r.T)+t
    def metrics(points,params):
        r,s,t=components(params);d=tree.query(target_to_cloud(points,params),workers=2)[0]*s
        return dict(median_m=float(np.median(d)),mean_m=float(np.mean(d)),p90_m=float(np.quantile(d,.9)),within_half_m=float(np.mean(d<.5)),count=len(d))
    receipt=dict(seed=20261125,fit_frames=[130,144],heldout_frames=[160],fit_points_per_frame=4000,correspondence_cutoff_m=2.,outer_iterations=12,loss='soft_l1',f_scale_m=.3,rotation_bound_rad=.175,translation_bound_m=2.,log_scale_delta_bound=.3,scope='exploratory nearest-Gaussian-center registration; moving objects unfiltered; no training acceptance')
    (OUT/'LIDAR_REGISTRATION_PRE_RUN_PLAN.json').write_text(json.dumps(receipt,indent=2)+'\n')
    before=dict(fit=[metrics(x,p) for x in fit_scans],holdout=metrics(holdout,p)); iterations=[]
    for iteration in range(12):
        r,s,t=components(p);d,ind=tree.query(target_to_cloud(train,p),workers=2);mask=d*s<2.; matched=cloud[ind[mask]]; target=train[mask]
        if len(target)<1000:raise RuntimeError('insufficient correspondences')
        result=least_squares(lambda q:(project(matched,q)-target).reshape(-1),p,bounds=bounds,loss='soft_l1',f_scale=.3,max_nfev=30,ftol=1e-6,xtol=1e-6,gtol=1e-6)
        p=result.x;iterations.append(dict(iteration=iteration,matched=len(target),cost=float(result.cost),parameters=p.tolist(),optimizer_success=bool(result.success)))
        print(json.dumps(iterations[-1]),flush=True)
    after=dict(fit=[metrics(x,p) for x in fit_scans],holdout=metrics(holdout,p));r,s,t=components(p)
    report=dict(plan=receipt,before=before,after=after,scale=s,rotation=r.tolist(),anchor=anchor.tolist(),anchor_target=t.tolist(),iterations=iterations,limitations='Fit on scan 130/144; scan 160 temporal holdout only. Nearest centers are not surfaces; dynamic objects unfiltered. Data are one asset, time and scale hypotheses are camera-derived. This does not certify metric calibration or physical safety.')
    path=OUT/'LIDAR_REGISTRATION_EXPLORATORY.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
