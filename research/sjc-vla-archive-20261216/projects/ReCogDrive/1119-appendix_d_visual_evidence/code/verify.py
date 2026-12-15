"""Independent scalar replay of the depicted candidates and all alternatives at fixed neighbors."""
from select_cases import TASK,OLD,W,TOL
from common import inputs,read
from pathlib import Path
import json,hashlib
import numpy as np

def main():
    c,f,m,p,r,e=inputs()
    data=read(TASK/'cases.json');tok=m['tokens'];ids=e['indices'];lookup={int(i):j for j,i in enumerate(ids)}
    original=read(OLD/'v1_2/SELECTION.json')['specs']
    assert original==data['six']
    html=W/'doc/work-output/1113-operator_repair_case_figure/operator_repair_cases_V2.1.html'
    assert hashlib.sha256(html.read_bytes()).hexdigest()==next(k['sha256'] for k in read(OLD/'v2_1/DELIVERY_MANIFEST.json')['deliverables'] if k['path']==str(html))
    assert len(data['bank'])==32 and [a['operator'] for a in data['bank']]==list(range(1,33))
    assert all(len(set(x['session'] for x in group))==3 and len(set(x['tags'][0] for x in group))==1 for group in data['cross'])
    assert len(set(x[0]['operator'] for x in data['cross']))==6
    assert all(a['operator']==0 for a in data['identity'])
    allrows=data['bank']+sum(data['cross'],[])+data['identity']
    assert len(set(a['token'] for a in allrows+data['six']))==58
    t=np.load(f['arrays']['terms'],mmap_mode='r');edge=np.load(f['arrays']['edge'],mmap_mode='r')
    prev=np.load(f['previous']);after={int(prev[i]):int(i) for i in ids if int(prev[i]) in lookup}
    own=np.load(f['arrays']['conditional_own'],mmap_mode='r');margin=np.load(f['arrays']['conditional_marginal'],mmap_mode='r')
    records=[]
    def score(i,k,n,h):
        if int(prev[i]) not in lookup:return float(t[i,k,n,2])
        return float(t[i,k,n,int(edge[i,n,k,h])])
    def ch(i):return int(e['choice'][lookup[i]]) if i in lookup else 0
    for a in allrows:
        i=a['index'];j=a['test_row'];k=a['operator'];n=a['noise'];slots=a['slots']
        assert tok[i]==a['token'] and ids[j]==i and ch(i)==k==int(np.argmax(e['scores'][j]))
        v=np.empty((33,5));g=v.copy()
        for h in range(33):
            for s in range(5):
                v[h,s]=score(i,h,s,ch(int(prev[i])))
                g[h,s]=v[h,s]-score(i,0,s,ch(int(prev[i])))
                if i in after:
                    nn=after[i];g[h,s]+=score(nn,ch(nn),s,h)-score(nn,ch(nn),s,0)
        for key,ar in zip(["deployed","chain","own","margin"],[v,g,own[i],margin[i]]):
            assert ar[:,n].max()-ar[k,n]<=TOL and ar.mean(1).max()-ar.mean(1)[k]<=TOL,(i,k,n,key,ar[:,n].max()-ar[k,n],ar.mean(1).max()-ar.mean(1)[k],ar.dtype)
        assert np.allclose(v[k],e['selected_per_noise'][j],atol=TOL,rtol=0)
        assert np.allclose(v[slots,n],a['score'],atol=TOL,rtol=0) and np.allclose(v[slots].mean(1),a['mean_score'],atol=TOL,rtol=0)
        assert np.array_equal(e['scores'][j,slots],a['u'])
        assert len(set(slots))==len(slots) and a['tags'][-1]!=a['tags'][-2]
        assert min(v[k,n]-v[h,n] for h in slots[-2:])>1
        records.append({'token':a['token'],'ids':list(range(33)),'u':e['scores'][j].tolist(),'selected':k,'displayed_stream':n,'displayed_candidates':slots,'score_by_stream':v.tolist(),'joint_marginal_by_stream':g.tolist(),'base_neighbor_score_mean':own[i].mean(1).tolist(),'base_neighbor_marginal_mean':margin[i].mean(1).tolist(),'recorded_full_policy_mean_gain':float(e['selected_per_noise'][j].mean()-e['Base_per_noise'][j].mean())})
    for a in read(TASK/'events.json'):
        i=tok.index(a['token']);assert ch(i)==a['operator']
        d=read(a['verified_replay']);metric=d['metrics'];s=metric['Base']
        tt=s['raw_collision_time_s'] if a['kind']=='collision' else s['raw_offroad_times_s'][0]
        assert a['event']==tt and a['noise']==d['case']['noise']
        assert a['repaired_DAC']==a['repaired_NC']==1 and abs(a['scores'][1]-e['selected_per_noise'][lookup[i],a['noise']])<TOL
    (TASK/'all_candidate_evidence.json').write_text(json.dumps(records,separators=(',',':')))
    summary={'paper_base':'b24113c','test_scenes':len(ids),'bank':32,'bank_unique_top':sum(a['ties']==1 for a in data['bank']),'cross':len(data['cross'])*3,'identity':len(data['identity']),'critical_events':6,'verified_distinct_scenes':58,'matched_stream_and_five_mean_checks':'33 candidates, deployed and Base neighbors, own and marginal','minimum_official_policy_gain_atlas':min(z['recorded_full_policy_mean_gain'] for z in records[:32]),'resource':'cached output, local CPU; no DLC','linked_sources':{'evaluation':r['result'],'final_policy':p['scorer'],'feedback':c['feedback'],'original_cases':str(OLD/'v1_2/SELECTION.json')}}
    (TASK/'verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

