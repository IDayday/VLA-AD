"""Verify complete, same-policy official scores against the two-primary-metric requirement."""
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np

TASK=Path(__file__).resolve().parents[1];OUTPUT=TASK/'results/two-primary-scorecard';STRICT={'v1':93.,'v2':90.7,'navhard':45.};RELAXED={'v1':92.3,'v2':90.1,'navhard':45.}

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rel(p):return str(Path(p).relative_to(TASK))

def verify_official(root,proto,name):
    p=root/'complete.json'
    if not p.exists():return None
    d=read(p)
    if not d['full_split_covered'] or d['status']!='complete' or d['protocol']!=proto or d['scenes']!=(5912 if proto=='navhard' else 12146) or (proto=='navhard' and d['groups']!=225):raise ValueError(f'Unexpected incomplete formal result {p}')
    if name not in d['models']:return None
    return {'points':float(d['models'][name]['value']),'scene_count':d['scenes'],'native_receipt':rel(p),'native_receipt_sha256':sha(p),
            'predictions_sha256':d['predictions'][name]['sha256'],'name':name,'full_groups':d.get('groups')}

def joint_confidence(v1,v2):
    if v1['predictions_sha256']!=v2['predictions_sha256'] or v1['name']!=v2['name']:raise ValueError('Two thresholds cannot be attributed to different actions')
    frames={}
    for proto,result in [('v1',v1),('v2',v2)]:
        f=(TASK/result['native_receipt']).parent/result['name']/'per-scene.csv.gz'
        with gzip.open(f,'rt',newline='') as inp:rows=list(csv.DictReader(inp))
        frames[proto]={r['token']:r for r in rows}
        if len(rows)!=12146 or len(frames[proto])!=12146:raise ValueError('Expected official per-scene rows')
    ids=sorted(frames['v1']);assert set(ids)==set(frames['v2']);groups,ix=np.unique([frames['v2'][i]['log_name'].rsplit('_',2)[0] for i in ids],return_inverse=True)
    draws=np.random.default_rng(271054).integers(len(groups),size=(10000,len(groups)));est={};ci={}
    for proto,result in [('v1',v1),('v2',v2)]:
        vals=np.array([float(frames[proto][t]['score'] or 'nan') for t in ids])*100.;good=np.isfinite(vals);counts=np.bincount(ix[good],minlength=len(groups));total=np.bincount(ix[good],weights=vals[good],minlength=len(groups));
        if abs(vals[good].mean()-result['points'])>1e-5:raise ValueError('Published pooled score cannot be reproduced from its per-scene rows')
        est[proto]=total[draws].sum(1)/counts[draws].sum(1);ci[proto]=np.quantile(est[proto],[.025,.975]).tolist()
    return {'recordings':len(groups),'draws':len(draws),'by_recording_ci95':ci,'joint_fraction_strict':float(np.mean((est['v1']>=93)&(est['v2']>=90.7))),
            'joint_fraction_conditional_relaxed':float(np.mean((est['v1']>=92.3)&(est['v2']>=90.1))),'scope':'paired source-recording resampling conditional on the primary fixed checkpoint and official finite scene scoring'}

def add_official(board,label,roots,identity,name,role):
    found={k:r for k,root in roots.items() if (r:=verify_official(root,k,name)) is not None}
    if not found:return
    row={'identity':identity,'role':role,'scores':{k:v['points'] for k,v in found.items()},'sources':found}
    if set(('v1','v2'))<=set(found):row['joint_bootstrap']=joint_confidence(found['v1'],found['v2'])
    board[label]=row

def baseline(board):
    fc=TASK/'results/first-objective-confirmation/complete.json';d=read(fc);nav=TASK/'runtime/navsafe_senior_ppu/runs/formal-s0-v1/complete.json';n=read(nav);hu=TASK/'results/hugsim-controller-sensitivity/complete.json';h=read(hu);al=TASK/'results/alpasim-frozen-paired/complete.json';a=read(al)
    score={k:float(v['by_seed']['rank-levels'][1]) for k,v in d['protocols'].items()};ns={k:float(x['mean_driving_score']) for k,x in n['scoring']['arms'].items()}
    assert n['scenes']==280 and not n['target_met_against_both'] and ns['primary']>50
    score['navsafe']=ns['primary'];score['hugsim']=float(h['mean_hd'][0][0]);board['ReCogDrive rank-levels s2']={'identity':'original registered representative','role':'primary','scores':score,
        'navsafe_comparators':ns,'navsafe_pass':bool(ns['primary']>50 and all(ns['primary']-ns[k]>=3 for k in ('control','il-base'))),'hugsim_pass':False,
        'ordinary_alpasim':a['direct'],'sources':[rel(x) for x in (fc,nav,hu,al)]}
    f=TASK/'runtime/extra_teacher_final_v1/report/complete.json';d=read(f);arm=d['primary_arm'];scores={v:x['by_arm'][arm]['representative_score']['value_pp'] for v,x in d['protocols'].items()};board['Qwen front + DrivoR v1/rank']={'identity':d['protocols']['v1']['by_arm'][arm]['frozen_representative'],'role':'registered strong control','scores':scores,'sources':[rel(f)]}

def main():
    board={};baseline(board);controls=TASK/'runtime/edge-full-controls';w4=TASK/'runtime/edge-proposal-transfer/full/evaluation-v1';locked=controls/'native-v1/confirmation-lock.json'
    for bone in ('release','sft-g2'):
        w=controls/'trained-v1'/bone/'drivor-v1-270991/weights.pt';m='drivor-v1-270991';roots={v:controls/'benchmark-v1'/split/bone/f'edge-full-{bone}-{split.lower()}-{v}' for v,split in [('v1','TEST'),('v2','TEST'),('navhard','NAVHARD')]}
        if w.is_file():add_official(board,'Edge '+bone+' DrivoR s270991',roots,sha(w),m,'B-selected primary' if locked.is_file() and read(locked)['main_nomination']['bone']==bone and read(locked)['main_nomination']['method']=='drivor-v1' else 'registered full-A comparator')
    if (w4/'confirmation-lock.json').is_file():
        nom=read(w4/'confirmation-lock.json')['nomination'];b=nom['bone'];s=nom['representative_seed'];m=f'{nom["method"]}-{s}';roots={v:w4/split/b/f'world4s-full-{b}-{split.lower()}-{v}' for v,split in [('v1','TEST'),('v2','TEST'),('navhard','NAVHARD')]};add_official(board,f'Edge {b} World {m}',roots,nom['weights_by_seed'][str(s)],m,'B-selected primary')
    cal=TASK/'runtime/edge-full-support';select=cal/'design/freeze.json'
    if select.exists():
        m='native-soft-mix-271011';roots={v:cal/'evaluation'/split/('official-'+v) for v,split in [('v1','TEST'),('v2','TEST'),('navhard','NAVHARD')]};add_official(board,'G2 actual-action mixed critic',roots,read(select)['weights'][m],m,'preregistered primary')
    scale=TASK/'runtime/edge-scale-support/evaluation'
    for group in ('base','aux'):
        path=scale/group/'design/freeze.json'
        if not path.is_file():continue
        selected=read(path);n=selected['b_nominee'];main='nativeS-softS' if group=='base' else 'true-context';
        for m in dict.fromkeys((main,n)):
            if m not in selected['weights']:continue
            lam=selected['lambda'][m];code=f'{m}-l{round(2*lam)}';roots={v:scale/group/split/('native-'+v) for v,split in [('v1','TEST'),('v2','TEST'),('navhard','NAVHARD')]}
            add_official(board,f'G2 scale {group}/{code}',roots,selected['weights'][m]+f'/lambda={lam}',code,'registered or B-selected')
    hd=TASK/'runtime/edge-hugsim/formal-v1'
    if (hd/'complete.json').is_file():
        proof=read(hd/'complete.json'); protocol=read(hd/'protocol.json'); key='Edge sft-g2 DrivoR s270991'
        if (proof['status']!='HUGSIM_STRICT_S0_PAIRED_NATIVE_COMPLETE' or proof['protocol_sha256']!=sha(hd/'protocol.json')
                or proof['scenarios']!=436 or proof['reconstructions']!=81 or board[key]['identity']!=protocol['models']['main']['weights_sha256']):
            raise ValueError('Full direct-head HUGSIM and official policy identities must agree')
        head=proof['metrics']['main']; expert=proof['metrics']['expert']['hdscore']; delta=100*(head['hdscore']-expert)
        board[key]['scores']['hugsim']=head['hdscore'];board[key]['hugsim_pass']=bool(head['hdscore']>.45 and delta>=2)
        board[key]['hugsim_reference']={'original_g2_expert_hd':expert,'delta_points':delta,'receipt':rel(hd/'complete.json')}
    hugroot=TASK/'runtime/edge-hugsim/proposals-v1'
    for stage in ('winner','native-soft-mix','all'):
        hpath=hugroot/(stage+'-native-paired.json')
        if not hpath.is_file():continue
        h=read(hpath);frozen=read(hugroot/'freeze.json')
        status_name='HUGSIM_CALIBRATED_PROPOSAL_MATCHED_NATIVE_COMPLETE' if stage=='native-soft-mix' else 'HUGSIM_FROZEN_PROPOSAL_MATCHED_NATIVE_COMPLETE'
        lock_field='policy_lock_sha256' if stage=='native-soft-mix' else 'frozen_policy_sha256'
        if (h['status']!=status_name or h['scenes']!=436 or h['reconstructions']!=81
                or h[lock_field]!=sha(hugroot/'freeze.json')):raise ValueError('Unexpected HUGSIM evidence')
        for arm,label in [('winner','Edge sft-g2 World winner-271011'),('native-soft-mix','G2 actual-action mixed critic')]:
            if arm not in h['mean_points'] or label not in board or arm+'_minus_expert' not in h['paired']:continue
            row=board[label]
            if row['identity']!=frozen['models'][arm]['weights_sha256']:raise ValueError('HUGSIM policy differs from NAVSIM')
            points=h['mean_points'][arm]['hdscore'];gain=h['paired'][arm+'_minus_expert']['hdscore']
            row['scores']['hugsim']=points/100
            row['hugsim_pass']=bool(points>45. and gain['delta_points']>=2.)
            row['hugsim_reference']={'original_g2_expert_hd':h['mean_points']['expert']['hdscore']/100,'delta_points':gain['delta_points'],
                                     'paired_95':gain['reconstruction_bootstrap95'],'receipt':rel(hpath)}
    for row in board.values():
        scores=row['scores'];strict=[k for k,t in STRICT.items() if scores.get(k,-1)>=t];conditional=[k for k,t in RELAXED.items() if scores.get(k,-1)>=t]
        for k in ('navsafe','hugsim'):
            if row.get(k+'_pass'):strict.append(k);conditional.append(k)
        row['strict_primary']=strict;row['conditional_thresholds_only']=conditional
    OUTPUT.mkdir(parents=True,exist_ok=True);data={'as_of_utc':datetime.now(timezone.utc).isoformat(),'minimum_strict_primary_metrics':2,'thresholds':STRICT,'conditional_thresholds':RELAXED,
      'status':'two_or_more_strict' if any(len(v['strict_primary'])>=2 for v in board.values()) else 'fewer_than_two_verified_for_one_model',
      'models':board,'caveat':'60/45 percent are operational quotas. Conditional NAVSIM thresholds are displayed separately and never silently used in the strict count. AlpaSim is ordinary.'}
    with NamedTemporaryFile(dir=OUTPUT,mode='w',delete=False) as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n');temp=Path(f.name)
    temp.replace(OUTPUT/'current.json');print(data['status'],[(k,v['strict_primary']) for k,v in board.items()],flush=True)

if __name__=='__main__':main()
