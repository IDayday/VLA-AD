"""Compare the direct policy to both its matched objective baseline and the public IL under identical starts."""
import json
from pathlib import Path
import numpy as np
from score_pack import digest
from freeze_final import DEST
from paired_scores import clustered
from transfer_hugsim import episode_dir

def read(p):return json.loads(p.read_text())

def load(arm):
    root=Path(f'runtime/transfer_raw1536_final_{arm}_strict_upstream_s0')
    ss=read(root/'summary.json');pr=read(root/'protocol.json')
    if ss['engineering'] or (ss['complete_episodes'],ss['paired_initial_states_verified'])!=(872,436):raise ValueError('Incomplete strict HUGSIM S0')
    by={}
    for job in pr['episodes']:
        row=read(episode_dir(root,job)/'accepted.json')
        assert job['noise']==0 and job['controller']=='strict_upstream' and row['job']==job
        key=(job['scenario_id'],job['arm'])
        if key in by:raise ValueError('Duplicate formal episode')
        by[key]=row
    return ss,by,digest(root/'summary.json')
def main():
    a,ar,ad=load('primary');b,br,bd=load('control')
    if set(ar)!=set(br):raise ValueError('Unmatched scenario population')
    scenes=sorted({scene for scene,_ in ar});groups=[];scores=[];output=[]
    for s in scenes:
        items=[ar[s,'learned'],br[s,'learned'],ar[s,'native-il'],br[s,'native-il']]
        first=('initial_rgb_sha256','initial_state_sha256','simulator_seed','first_policy_seed')
        for attr in first:
            if len({i[attr] for i in items})!=1:raise ValueError(f'Different {attr} at {s}')
        rec=items[0]['job']['reconstruction'];groups.append(rec)
        vals=[r['official']['hdscore'] for r in items];scores.append(vals)
        output.append(dict(scenario=s,reconstruction=rec,primary=vals[0],control=vals[1],native=vals[2],repeat_native=vals[3]))
    y=np.array(scores);groups=np.array(groups)
    if len(scenes)!=436 or len(set(groups))!=81:raise ValueError('Wrong HUGSIM cohort')
    def diff(i,j):
        stat=clustered(y[:,i]-y[:,j],groups)
        return dict(mean=stat['mean_points'],cluster_CI95=stat['ci95_session_points'],clusters=stat['recordings'])
    proof=dict(protocol='strict_upstream, S0, all 436 cases',scenarios=len(scenes),reconstructions=len(set(groups)),same_first_observations=True,
               selection_sha256=digest(DEST/'selection.json'),input_summary_sha256=[ad,bd],mean_hd=dict(zip(['primary','control','native','repeat_native'],y.mean(0).tolist())),
               primary_minus_control=diff(0,1),primary_minus_native=diff(0,2),max_native_repeat_difference=float(np.abs(y[:,2]-y[:,3]).max()),per_scenario=output)
    target=Path('records/frozen-hug-strict.json');target.write_text(json.dumps(proof,indent=2)+'\n')
    print({k:v for k,v in proof.items() if k!='per_scenario'})
if __name__=='__main__':main()
