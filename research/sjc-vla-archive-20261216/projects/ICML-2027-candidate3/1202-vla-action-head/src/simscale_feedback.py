"""Measure each frozen planner's actual short-window feedback and four-second outcome on synthetic TRAIN siblings."""
import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from clean_bank import score
from pack_labels import atomic_json
from simscale_build import target_path,get_cache,describe,OUT
from simscale_panel import PANEL,ROOT
from simscale_policies import DEST,CONTRACT

RECORD=ROOT/'cache/simscale-feedback'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def signed_margin(states,shape,geometry):
    center_offset,length,width=shape
    xy=states[:,:2]
    forward=np.stack([np.cos(states[:,2]),np.sin(states[:,2])],axis=-1)
    left=np.stack([-forward[:,1],forward[:,0]],axis=-1)
    center=xy+center_offset*forward
    bound=geometry[3:5]
    n=geometry[5:7]
    return (center-bound)@n-.5*(length*np.abs(forward@n)+width*np.abs(left@n))


def init():
    global GRID
    score.initialize('v2.2','TRAIN',.5,ROOT/'cache/simscale-native-runtime')
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    GRID={dt:TrajectorySampling(num_poses=round(4/dt),interval_length=dt) for dt in (.1,.5)}


def measure(indices):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    result=[]
    for i in indices:
        r=ROWS[i]
        uid=r['uid']
        cache=score.load_cache(target_path(uid))
        vp=cache.ego_state.car_footprint.vehicle_parameters
        dimensions=(vp.rear_axle_to_center,vp.length,vp.width)
        stored={}
        values=[]
        for plans,interval in MOTIONS:
            a=plans[i]
            key=(interval,a.tobytes())
            if key not in stored:
                row=score.score_plan(cache,a,'v2.2','TRAIN',cache.log_name,uid,GRID[interval])
                se2=row['ego_simulated_states'][:,StateIndex.STATE_SE2]
                if se2.shape!=(41,3) or np.max(np.abs(se2[0,:2]-GEOMETRY[i,:2]))>1.e-5:
                    raise ValueError(f'Incorrect native motion frame {uid}')
                g=float(row['multiplicative_metrics_prod'])
                d=float(score.scorer._progress_raw[1])
                w=np.array(row['weighted_metrics_array'],copy=True)
                from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W
                w[W.TWO_FRAME_EXTENDED_COMFORT]=0
                y=g*float(row['weighted_metrics']@w)/float(w.sum())
                check=se2[[0,5,10,40]]
                stored[key]=(check,signed_margin(check,dimensions,GEOMETRY[i]),
                     np.asarray([row['drivable_area_compliance'],row['no_at_fault_collisions'],row['time_to_collision_within_bound'],
                              row['ego_progress'],g,d,y]))
            values.append(stored[key])
        footprint=cache.ego_state.car_footprint.geometry
        objects=cache.current_tracked_objects[0].tracked_objects.tracked_objects
        closest=min((footprint.distance(obj.box.geometry) for obj in objects),default=100.)
        result.append((*[np.stack(items) for items in zip(*values)],int(cache.timepoint.time_us),min(100.,closest)))
    return [np.stack(c) for c in zip(*result)]


def engineering():
    global ROWS,MOTIONS,GEOMETRY
    import simscale_metrics as sim
    fixture=ROOT/'evidence/simscale-policy-fixture'
    ROWS=json.loads(PANEL.read_bytes())['rows'][:3]
    sim.init()
    GEOMETRY=np.stack([describe(get_cache(r)) for r in ROWS])
    MOTIONS=[]
    for name in ('direct-execution','independent-dictionary','constant-velocity'):
        with np.load(fixture/name/'side-0.npz') as z:
            if not np.array_equal(z['ix'][:3],np.arange(3)):raise ValueError('Unexpected DSW fixture identities')
            MOTIONS.append((z['poses'][:3],float(z['interval'])))
    init()
    states,margins,metrics,times,objects=measure([0,1,2])
    if (states.shape!=(3,3,4,3) or not np.isfinite(margins).all() or not np.isfinite(metrics).all()
            or not np.isfinite(objects).all() or times.shape!=(3,)):
        raise ValueError('Invalid feedback timing or geometry')
    atomic_json(fixture/'feedback-PASS.json',{'status':'PASS','rows':3,'policies':3,'intervals':[.1,.5],
        'measured_native_trajectories':9,'engineering_values_remain_separate':True})


def run(a):
    global ROWS,MOTIONS,GEOMETRY
    ROWS=json.loads(PANEL.read_bytes())['rows']
    public=json.loads((DEST/'PASS.json').read_bytes())
    native=json.loads((OUT/'PASS.json').read_bytes())
    if (sha(CONTRACT)!=public['contract_sha256'] or native['rows']!=len(ROWS) or sha(OUT/'labels.npz')!=native['sha256']):
        raise ValueError('Changed panel, policy or native geometry')
    with np.load(OUT/'labels.npz') as z:
        GEOMETRY=z['map_geometry']
        if list(z['uid'])!=[r['uid'] for r in ROWS]:raise ValueError('Label UID mismatch')
    MOTIONS=[]
    for p in public['policies']:
        if sha(p['path'])!=p['sha256']:raise ValueError('Frozen policy decisions changed')
        with np.load(p['path']) as z:
            if list(z['uid'])!=[r['uid'] for r in ROWS]:raise ValueError('Frozen decision UID mismatch')
            MOTIONS.append((z['poses'],float(z['interval'])))
    primary=[i for i,r in enumerate(ROWS) if r['teacher']=='pdm']
    if len(primary)!=12288:raise ValueError('Need three PDM sibling observations for every parent')
    blocks=[primary[i:i+24] for i in range(0,len(primary),24)]
    if a.smoke:
        blocks=[blocks[0][:3]]
    folder=RECORD/('smoke' if a.smoke else 'full')
    folder.mkdir(parents=True,exist_ok=True)
    signature={'native':native['sha256'],'policies':sha(DEST/'PASS.json'),'analysis':sha(Path(__file__)),
               'scope':'three planner-based synthetic states per original TRAIN parent'}
    identity=folder/'seal.json'
    if identity.exists() and json.loads(identity.read_bytes())!=signature:raise ValueError('Changed experiment identity')
    if not identity.exists():atomic_json(identity,signature)
    pending=[]
    for i,b in enumerate(blocks):
        p=folder/f'block-{i:04d}.npz'
        if p.with_suffix('.json').exists():
            j=json.loads(p.with_suffix('.json').read_bytes())
            if j['indices']!=b or j['sha256']!=sha(p):raise ValueError('Incomplete existing feedback block')
        else:pending.append((i,b))
    if pending:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(pending)),mp_context=mp.get_context('fork'),initializer=init) as pool:
            for (i,b),v in zip(pending,pool.map(measure,[g for _,g in pending]),strict=True):
                p=folder/f'block-{i:04d}.npz'
                tmp=p.with_suffix('.pending.npz')
                np.savez_compressed(tmp,ix=b,se2=v[0],margin=v[1],metrics=v[2],time_us=v[3],nearest_obstacle_m=v[4])
                tmp.replace(p)
                atomic_json(p.with_suffix('.json'),{'indices':b,'sha256':sha(p)})
                if i%20==0:print(i+1,len(blocks),flush=True)
    merged={}
    for i in range(len(blocks)):
        with np.load(folder/f'block-{i:04d}.npz') as z:
            for k in z.files:merged.setdefault(k,[]).append(z[k])
    data={k:np.concatenate(p) for k,p in merged.items()}
    ix=data['ix']
    data['geometry']=GEOMETRY[ix]
    aux=np.load(ROOT/'cache/simscale-prefix-v1/aux.npy',mmap_mode='r')
    data['aux']=aux[ix]
    for k in ('origin','part','uid','session','round'):data[k]=np.array([ROWS[i][k] for i in ix])
    data['policy']=np.array([p['name'] for p in public['policies']])
    out=folder/'measurements.npz'
    tmp=out.with_suffix('.pending.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(out)
    atomic_json(folder/'PASS.json',{'status':'PASS','rows':len(ix),'heads':len(MOTIONS),'source':sha(out),'ticks_s':[0,.5,1,4],
                'metrics':['DAC','NC','TTC','EP','gate','D_m','v2_noEC'],'margin':'minimum body projection onto the initial nearest road-edge tangent half-plane'})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=42)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--fixture',action='store_true')
    args=p.parse_args()
    engineering() if args.fixture else run(args)
