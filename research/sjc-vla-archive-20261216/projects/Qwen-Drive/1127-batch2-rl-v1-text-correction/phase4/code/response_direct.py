"""Adaptive exact tests for different grounded primary actions and the order of compatible controls."""
import json,time,re
from pathlib import Path
from state import DATA,WORK3,read,write,submit,current_requests,immutable_request,exclusive
from screen_search import key,acceptance_state,submitted,fixed
from card_search import lower_initial

def candidates(spec,guide):
    now=spec.get('now',[]);keep=spec.get('maintain',[]);release=spec.get('release','').strip();fact=spec.get('fact','').strip()
    if not isinstance(now,list) or not isinstance(keep,list) or not all(isinstance(v,str) for v in now+keep):return []
    guide=guide or {}; lateral=guide.get('lateral_and_yaw_fraction',0)>guide.get('longitudinal_fraction',0)
    text=[]
    for i,n in enumerate(now):
        for j,m in enumerate(keep):
            a=n.strip().rstrip('.'); b=m.strip().rstrip('.')
            if not a or not b or a==b:continue
            both=b+'. '+a+'.' if lateral else a+'. '+b+'.'
            joined=b+' and '+lower_initial(a)+'.' if lateral else a+' and '+lower_initial(b)+'.'
            # Advance the verified simultaneous constraint when the corresponding offline component is decisive.
            text.append((i,j,'current_and_hold',both))
            if release:
                text.append((i,j,'both_then_conditional_release',both+' '+release))
                text.append((i,j,'one_sentence_control_then_release',joined+' '+release))
            if fact:
                text.append((i,j,'grounded_current_and_hold',fact+' '+joined))
    return text
def main():
    while not (DATA/'target-reached').exists() and not (DATA/'stop-direct-response').exists():
        q=len(list((DATA/'incoming').glob('*.json')))
        if q>=120:time.sleep(12);continue
        done,ledger=acceptance_state();roster=read(DATA/'roster.json')
        rows=[]
        for seq_file in (DATA/'sequences').glob('*.json'):
            t=seq_file.stem
            if t not in roster or t in done:continue
            spec=read(seq_file)
            if not spec.get('evidence'):continue
            guide=DATA/'reference-tests'/f'{t}.json'
            u=fixed(guide).get('closest_tested_passing',{}) if guide.exists() else {}
            amp=u.get('mean_xy_displacement_m',1.)
            srcsig=key(json.dumps(spec,sort_keys=True,ensure_ascii=False))
            finished=DATA/'direct-response'/t/f'complete-{srcsig}'
            if finished.exists():continue
            reqs=current_requests(t);used_axes=[]; tested=[]
            for p in reqs:
                prop=immutable_request(p)['proposal'];d=ledger['runs'].get(f'{t}/{p.parent.name}')
                if prop.get('method')=='response_direct' and prop.get('specification')==srcsig:
                    used_axes.append((prop['now_index'],prop['hold_index'],prop['construction']))
                    if d:tested.append(d)
            if len(tested)<len(used_axes):continue
            ceiling=4 if amp<=.20 or roster[t]['best_safe_mean']>=.65 or any(v['mean']>=.65 for v in tested) else 2
            if len(tested)>=ceiling:
                finished.parent.mkdir(parents=True,exist_ok=True);finished.touch();continue
            previous=submitted(t); pool=[o for o in candidates(spec,u) if o[3] not in previous and len(o[3])<560]
            if not pool:
                finished.parent.mkdir(parents=True,exist_ok=True);finished.touch();continue
            # First test an alternative actuator instruction, then a distinct compatible spatial/longitudinal constraint.
            combos={(i,j) for i,j,_ in used_axes}
            pool.sort(key=lambda o:((o[0],o[1]) in combos,o[0]==0 and not used_axes,
                                   o[2] in {m for _,_,m in used_axes},len(o[3].split())))
            rows.append((len(tested),amp,-roster[t]['best_safe_mean'],t,pool[0],spec,srcsig,u))
        for _,_,_,t,(i,j,method,txt),spec,sig,g in sorted(rows,key=lambda x:x[:4])[:min(55,130-q)]:
            path=DATA/'direct-response'/t/f'{key(txt)}.json'
            write(path,dict(token=t,text=txt,method='response_direct',parent=str(DATA/'sequences'/f'{t}.json'),evidence=spec['evidence'],
                 specification=sig,now_index=i,hold_index=j,construction=method,
                 strategy='切换已有图证支持的当前动作或同时保持的约束；用离线验证有效的沿路/车道分量决定两者的具体优先顺序并重新实测。',offline_components=g))
            try:submit(t,path)
            except ValueError as exc:
                if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'direct-response.lock',wait=True):main()
