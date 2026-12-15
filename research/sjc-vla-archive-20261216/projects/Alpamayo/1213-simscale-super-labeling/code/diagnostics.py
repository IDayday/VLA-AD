"""Paired changes, motion threshold sensitivity, timing and the separate prompt probe."""
from analyze import *
import numpy as np

def paired(rows,base):
    result={}
    for k in ['up','down','all']:
        data=[(x,base[x['token']]) for x in rows if (x['trend']==k or k=='all' and x['trend'] in ('up','down')) and x['seed']==base[x['token']]['seed']]
        b=sum(x['speed_check']=='match' and y['speed_check']!='match' for x,y in data)
        c=sum(x['speed_check']!='match' and y['speed_check']=='match' for x,y in data)
        p=min(1.,sum(math.comb(b+c,i) for i in range(min(b,c)+1))*2/2**(b+c))
        result[k]=dict(n=len(data),gain=b,loss=c,exact_p=p,new_matches=sum(x['speed_check']=='match' for x,y in data),
            base_matches=sum(y['speed_check']=='match' for x,y in data))
    return result

def measure():
    facts=read(DATA/'motion.json')
    old=read(DATA/'a64.json')
    outputs={r['token']:r for r in stream(DATA/'labels4.jsonl')}
    freeze=read(DATA/'roster.json')
    short={k:describe(d,facts[k],4) for k,d in outputs.items()}
    a=[x for x in short.values() if x['group']=='A']
    a64={k:describe(d,facts[k],6.4) for k,d in old.items()}
    summary={'A':paired(a,a64)}
    sensitivity=[]
    for delta in [1.,1.5,2.]:
        for g in ['A64','A','B','C']:
            entries=a64.values() if g=='A64' else [r for r in short.values() if r['group']==g]
            for sign,tr in [(1,'up'),(-1,'down')]:
                actions=[]
                for r in entries:
                    v=np.asarray(facts[r['token']]['speeds'])
                    w=np.r_[v[0],v[1:].reshape(4,2).mean(1)]
                    if (w[-1]-w[1])*sign>=delta and (np.diff(w)*sign).min()>=-.3:
                        actions.append(r['action'])
                sensitivity.append(dict(threshold=delta,group=g,trend=tr,n=len(actions),match=actions.count(tr),opposite=actions.count('down' if tr=='up' else 'up'),stop=actions.count('stop')))
    save_csv(DATA/'sensitivity.csv',sensitivity)
    summary['sensitivity']=sensitivity
    for group in ['A','B','C']:
        items=[r for r in short.values() if r['group']==group]
        summary['checks_'+group]=dict(speed_opposite=sum(x['speed_check']=='opposite' for x in items),
            no_slowdown=sum(x['action']=='stop' and min(facts[x['token']]['speeds'][1:])>.5 and x['trend']=='up' for x in items),
            late_stop=sum(x['action']=='stop' and x['v4']<.5 for x in items),
            time_flags_aux_only=sum(x['any_overtime'] and not x['chain_overtime'] for x in items),
            n_recovery=sum(x['recover'] for x in items),n_recovery_adjust=sum(x['recover'] and x['steering']=='adjust' for x in items))
    hint=[]; records=[]; baseline=[]
    for r in read(DATA/'hint.json'):
        token=r['token'];p=WORK/'hint'/(token+'.json')
        if not p.exists(): continue
        d=read(p);records.append(d)
        assert d['token']==token and d['conditioning']['future_trajectory_steps']==40
        if 'error' in d or token not in short:continue
        assert d['camera_paths_by_frame']==outputs[token]['camera_paths_by_frame'] and d['conditioning']==outputs[token]['conditioning']
        x=describe(d,facts[token],4)
        if x['seed']!=short[token]['seed']:continue
        hint.append(x);baseline.append(short[token])
    dump(DATA/'hint-output.json',records)
    if hint:save_csv(DATA/'hint-screen.csv',hint)
    h=dict(attempts=len(records),successful=sum('error' not in d for d in records),paired=len(hint),
           same=sum(norm(x['text'])==norm(y['text']) for x,y in zip(hint,baseline)))
    for k,rs in [('hint',hint),('baseline',baseline)]:
        h[k]={g:count([x for x in rs if x['group']==g]) for g in ['B','C']}
        h[k]['pair']=paired_c([x for x in rs if x['group']=='C'])[1]
    h['paired_speed']=paired([x for x in hint if x['group']=='B'],short)
    summary['hint']=h
    job=read(REC/'inference.json')
    latencies=[r['seconds'] for r in outputs.values()]
    summary['time']=dict(wall_seconds=job['elapsed'],throughput=job['n']/job['elapsed'],median=np.median(latencies),p90=np.quantile(latencies,.9),peak=max(s['peak_gib'] for s in job['states']))
    dump(REC/'diagnostics.json',summary)
    print(summary['A'],h['paired_speed']['all'],h['paired'],summary['time'])
if __name__=='__main__':measure()
