"""Build physical previous-menu/current-menu compatibility for a separately scheduled chronological policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
from agentinput_credit import INPUT
from credit_inertia import Tracker,observation,shift
from credit_inertia_agentinput import tracker_state,OVERLAP_STEPS
from credit_inertia_agentinput_export import requests
from credit_inertia_formal_data import frame_window
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

BASE=ROOT/'cache/agentinput-memory-edges-v1'


def setup():
    global TRACK
    TRACK=Tracker()


def physics(edge):
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    i,j=edge;local=STATES[j]
    before=TRACK.run(tracker_state(local[-2],prior=True),TRACK.vocabulary[IDS[i]])
    current=TRACK.run(tracker_state(local[-1]),TRACK.vocabulary[IDS[j]])
    matrix=TRACK.comfort_matrix(before,current,OVERLAP_STEPS)
    ij=np.array([(int(j*13)%64,int(j*41)%64),(int(i*37+3)%64,int(i*7+2)%64)])
    a,b=ij.T
    t=np.arange(41-OVERLAP_STEPS)*.1
    direct=ego_is_two_frame_extended_comfort(current[b,:-OVERLAP_STEPS],before[a,OVERLAP_STEPS:],t)
    np.testing.assert_array_equal(matrix[a,b],direct)
    return np.packbits(matrix.reshape(-1))


def main(a):
    global IDS,STATES
    root=INPUT/a.split;meta=root/'observation';menu=root/'current'
    rc=read(meta/'PASS.json')
    if rc['source_sha256']!=sha(meta/'observed.npz') or rc['current_menu_sha256']!=sha(menu/'menu.npz'):raise ValueError('Unverified official frame')
    with np.load(meta/'observed.npz') as z:tokens=z['token'];STATES=z['local']
    with np.load(menu/'menu.npz') as z:np.testing.assert_array_equal(tokens,z['token']);IDS=z['ids']
    rows=requests(a.split)
    if a.fixture:tokens=tokens[:8];STATES=STATES[:8];IDS=IDS[:8];rows=rows[:8]
    if [r['token'] for r in rows]!=tokens.tolist():raise ValueError('Different schedule and sensor requests')
    index={t:i for i,t in enumerate(tokens)}
    graph=[]
    for j,r in enumerate(rows):
        # Only this online comparator uses recording scheduling metadata.
        # The independent four-frame comparator is generated from the other mask file.
        _,fr=frame_window(r);prev=fr[-2]['token'];i=index.get(prev)
        if i is None:continue
        if 'allowed_memory_predecessor' in r and r['allowed_memory_predecessor']!=prev:continue
        if r.get('chain',r['log_name'])!=rows[i].get('chain',rows[i]['log_name']):continue
        if shift(observation(fr[-2],r['session']),observation(fr[-1],r['session']))!=OVERLAP_STEPS:continue
        graph.append((i,j))
    if len(set(i for i,j in graph))!=len(graph) or len(set(j for i,j in graph))!=len(graph):raise ValueError('Online schedule joins or duplicates an earlier decision')
    out=BASE/('fixture' if a.fixture else a.split);out.mkdir(parents=True,exist_ok=True)
    prev=out/'PASS.json'
    identity={'official':sha(meta/'PASS.json'),'scope':a.split,'n':len(tokens),'edges':len(graph),'code':sha(Path(__file__))}
    if prev.exists():
        if read(prev)['identity']!=identity or read(prev)['digest']!=sha(out/'table.npz'):raise ValueError('Incompatible physical matrix cache')
        return
    with ProcessPoolExecutor(max_workers=min(a.workers,len(graph)),mp_context=mp.get_context('fork'),initializer=setup) as workers:
        bits=np.stack(list(workers.map(physics,graph,chunksize=8)))
    if bits.shape!=(len(graph),512):raise ValueError('Incomplete on-policy conditional incoming state')
    f=out/'table.npz';tmp=f.with_suffix('.pending.npz')
    np.savez_compressed(tmp,token=tokens,ids=IDS,edges=np.asarray(graph,dtype=np.int32),bits=bits);tmp.replace(f)
    atomic_json(prev,{'status':'PASS','identity':identity,'digest':sha(f),'source':'Observed local states, fixed 0.5 second overlap, chronological grouping for online-only comparator.',
                      'independent_physics_checks':2*len(graph),'rows_with_online_predecessor':len(graph),'all_requests':len(tokens)})
    print(a.split,len(graph),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'));p.add_argument('--workers',type=int,default=40)
    p.add_argument('--fixture',action='store_true');main(p.parse_args())
