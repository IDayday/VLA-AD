"""Account for the full native gain over the identical six raw score heads."""
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from six_components import T, rows

WORK=T.parents[1]
ROOT=T/'runtime/edge-target-explore'
DEST=T/'results/evening-scorecard/closed-deployment'
V2=WORK/'ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2'
deps=WORK/'Alpamayo/1121-first-baselines/work'
sys.path[:0]=[str(deps/'navsim/deps'),str(deps/'hugsim/runtime/deps'),str(V2),'/mnt/yehr_workspace/DrivoR/nuplan-devkit']
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort

A=(ROOT/'human-same-anchor-ab/initial/TEST/v1','e10-a00')
A_RAW=(ROOT/'human-same-anchor-ab/v1-argmax-control/v1','six-v1-argmax-mean')
A25=(ROOT/'human-a-v1-hug-only/TEST/v1','e10-a25')
B=(ROOT/'human-v2-reactive-transfer/fixed-hard-v2','v2-e40-a00')
B_RAW=(ROOT/'human-b-bounded-interpolation/TEST/v2','v2-score-only-six-mean')
EC='two_frame_extended_comfort'
NC='no_at_fault_collisions'
DAC='drivable_area_compliance'
TTC='time_to_collision_within_bound'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def proof(p):
    return {'path':str(p.relative_to(T)) if p.is_relative_to(T) else str(p),'sha256':sha(p)}


def estimate(d, index, draws, valid=None):
    if valid is not None:
        d=d[valid]; index=index[valid]
    counts=np.bincount(index,minlength=draws.shape[1])
    boot=(draws@np.bincount(index,weights=d,minlength=len(counts)))/(draws@counts)
    return {'mean':float(d.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'scenes':len(d)}


def load(pack, tokens, version):
    directory, arm=pack
    native=read(directory/'complete.json')
    body,avg,forecast_hash=rows(directory,arm)
    assert sorted(body)==tokens and native['protocol']==version and native['full_split_covered']
    phys=Path(native['predictions'][arm]['file'])
    assert sha(phys)==forecast_hash
    forecast=read(phys)
    plans=np.array([forecast[t] for t in tokens],dtype=np.float64)
    fields=[k for k in body[tokens[0]] if k not in ('token','log_name','start_time')]
    metrics={k:np.array([float(body[t][k]) if body[t][k] else np.nan for t in tokens]) for k in fields}
    out={'arm':arm,'complete':proof(directory/'complete.json'),'decisions':proof(phys),
         'native_rows':proof(directory/arm/'per-scene.csv.gz')}
    states=None
    if version=='v2':
        state_file=directory/arm/'states.npy'
        tokens_file=directory/'tokens.npy'
        assert sha(state_file)==native['models'][arm]['files_sha256']['states.npy']
        assert sha(tokens_file)==native['tokens_sha256'] and list(np.load(tokens_file))==tokens
        states=np.load(state_file,mmap_mode='r')
        assert states.shape==(len(tokens),41,11)
        out.update(states=proof(state_file),tokens=proof(tokens_file))
    return metrics,plans,states,avg,out


def compute_ec(cur,past,neighbors,seconds):
    out=np.full(len(neighbors),np.nan)
    present=np.flatnonzero(neighbors>=0)
    gaps=seconds[present]-seconds[neighbors[present]]
    overlaps=np.rint(gaps/.1).astype(int)
    assert np.all((gaps>0)&(gaps<.55))
    for length in np.unique(overlaps):
        assert length>0
        selected=present[overlaps==length]
        ts=np.arange(cur.shape[1]-length)*.1
        for offset in range(0,len(selected),256):
            idx=selected[offset:offset+256]
            out[idx]=ego_is_two_frame_extended_comfort(cur[idx,:-length],past[neighbors[idx],length:],ts)
    return out


def analyze(x,y,version,roster,index,draws,neighbors,seconds):
    tokens=sorted(roster)
    lm,lp,ls,lscore,left=load(x,tokens,version)
    rm,rp,rs,rscore,right=load(y,tokens,version)
    gates=[NC,DAC]
    weights={'ego_progress':5,TTC:5,'comfort':2}
    if version=='v2':
        gates+=['driving_direction_compliance','traffic_light_compliance']
        weights={'ego_progress':5,TTC:5,'lane_keeping':2,'history_comfort':2,EC:2}
    def factors(m):
        g=np.prod([m[k] for k in gates],axis=0)
        den=sum(w*np.isfinite(m[k]) for k,w in weights.items())
        q=sum(w*np.nan_to_num(m[k],nan=0.0) for k,w in weights.items())/den
        err=np.max(np.abs(g*q-m['score']))
        if err>1e-12:
            raise ValueError(f'{version} score reconstruction error {err}')
        return g,q,den,float(err)
    gl,ql,den,el=factors(lm);gr,qr,other,er=factors(rm)
    assert np.array_equal(den,other)
    mult=.5*(gl+gr)
    delta=100*(lm['score']-rm['score'])
    effects={'multiplicative_gate':100*(gl-gr)*(.5*(ql+qr))}
    for k,w in weights.items():
        effects[k]=100*mult*(w/den)*np.nan_to_num(lm[k]-rm[k],nan=0.0)
    assert abs(delta.mean()-(lscore-rscore))<1e-10 and np.max(np.abs(delta-sum(effects.values())))<1e-10
    same=np.all(lp==rp,axis=(1,2))
    dxy=np.max(np.linalg.norm(lp[:,:,:2]-rp[:,:,:2],axis=2),axis=1)
    table={k:estimate(v,index,draws) for k,v in effects.items()}
    table['overall']=estimate(delta,index,draws)
    out={'left':left,'right':right,'left_score':lscore,'right_score':rscore,'decomposition_pp':table,
         'max_native_reconstruction_error':[el,er],'identical_current_plans':int(same.sum()),
         'current_plan_xy_difference_over_1cm':int((dxy>.01).sum()),
         'per_scene_score_greater_by_one_point':int((delta>1).sum()),
         'per_scene_score_less_by_one_point':int((delta< -1).sum())}
    if version=='v2':
        valid=neighbors>=0
        assert int(valid.sum())==10040
        mixed={}
        for key,cur,past in [('00',rs,rs),('10',ls,rs),('01',rs,ls),('11',ls,ls)]:
            mixed[key]=compute_ec(cur,past,neighbors,seconds)
        for k,m in [('00',rm),('11',lm)]:
            assert np.array_equal(mixed[k],m[EC],equal_nan=True)
        state_diff=np.abs(ls[same]-rs[same])
        assert np.isfinite(state_diff).all() and np.max(state_diff)<1e-12
        out['identical_plan_state_arithmetic']={'max_abs':float(np.max(state_diff)),
            'scene_rows_with_any_floating_difference':int(np.any(state_diff!=0,axis=(1,2)).sum()),
            'max_by_state_column':state_diff.max(axis=(0,1)).tolist()}
        for k in gates+['ego_progress',TTC,'lane_keeping','history_comfort']:
            assert np.array_equal(lm[k][same],rm[k][same])
        e=mixed;fac=100*mult*weights[EC]/den
        cur=np.nan_to_num((e['10']-e['00']+e['11']-e['01'])/2)
        prev=np.nan_to_num((e['01']-e['00']+e['11']-e['10'])/2)
        assert np.max(np.abs(fac*(cur+prev)-effects[EC]))<1e-10
        out['ec_native_replays']={k:estimate(100*np.nan_to_num(v),index,draws,valid) for k,v in e.items()}
        out['ec_score_decomposition_pp']={'current_plan':estimate(fac*cur,index,draws),
              'previous_plan':estimate(fac*prev,index,draws),
              'effect_with_identical_current_command_over_all_rows':estimate(delta*same,index,draws),
              'rows_identical_current_command_with_EC_flip':int(np.count_nonzero(same&valid&(e['11']!=e['00']))),
              'both_margins_interaction_pp_on_EC':estimate(100*np.nan_to_num(e['11']-e['10']-e['01']+e['00']),index,draws,valid)}
        no_ec=[]
        for m,g in ((lm,gl),(rm,gr)):
            isolated=g*sum(w*m[k] for k,w in weights.items() if k!=EC)/14
            assert np.max(np.abs(isolated[~valid]-m['score'][~valid]))<1e-12
            no_ec.append(isolated)
        out['gain_without_extended_comfort']=estimate(100*(no_ec[0]-no_ec[1]),index,draws)
        out['separate_native_pdm_score_column_before_human_filter']=estimate(100*(lm['pdm_score']-rm['pdm_score']),index,draws)
        out['one_source_of_EC_CI']=estimate(100*np.nan_to_num(e['11']-e['00']),index,draws,valid)
    return out


def main():
    roster=rows(*B)[0]
    tokens=sorted(roster)
    groups,idx=np.unique([roster[t]['log_name'].rsplit('_',2)[0] for t in tokens],return_inverse=True)
    assert len(groups)==44 and len(tokens)==12146
    draws=np.random.default_rng(271622).multinomial(44,np.full(44,1/44),size=10000)
    logs=defaultdict(list);seconds=np.array([float(roster[t]['start_time']) for t in tokens])
    for i,t in enumerate(tokens):
        logs[roster[t]['log_name']].append(i)
    prev=np.full(len(tokens),-1)
    for items in logs.values():
        ix=sorted(items,key=seconds.__getitem__)
        for k,l in zip(ix,ix[1:]):
            if abs(seconds[l]-seconds[k])<=.55:
                prev[l]=k
    out={'population':len(tokens),'recordings':len(groups),'linked_pairs':int((prev>=0).sum()),'draws':len(draws),'seed':271622,
         'native_helper':proof(V2/'navsim/planning/simulation/planner/pdm_planner/scoring/pdm_comfort_metrics.py'),
         'mapping_and_weights':proof(V2/'navsim/planning/script/run_pdm_score_one_stage.py'),
         'v2_configuration':proof(V2/'navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml'),
         'signed_analysis':proof(T/'research/edge-reference-gain-components.md'),
         'scope':'Post-hoc within the selected complete native cohorts. Mixed adjacent plans define sensitivity diagnostics.'}
    for label,x,y,version in [('A_minus_same_six_v1_argmax',A,A_RAW,'v1'),
            ('A_quarter_minus_A_hard',A25,A,'v1'),('B_minus_same_six_v2_argmax',B,B_RAW,'v2')]:
        result=analyze(x,y,version,roster,idx,draws,prev,seconds)
        out[label]=result
        print(label,{k:round(v['mean'],5) for k,v in result['decomposition_pp'].items()},flush=True)
    path=DEST/'reference-gain-components.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

if __name__=='__main__':main()
