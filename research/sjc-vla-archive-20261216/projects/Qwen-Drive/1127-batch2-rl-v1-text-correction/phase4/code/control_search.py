"""Submit grounded language variants of physically tested steering or speed adjustments."""
import time
from state import DATA,read,write,submit,exclusive
from screen_search import acceptance_state,submitted,key

def main():
    while not (DATA/'target-reached').exists() and not (DATA/'stop-control-search').exists():
        done,_=acceptance_state();eligible=read(DATA/'accepted-pairs.json');roster=read(DATA/'roster.json')
        room=165-len(list((DATA/'incoming').glob('*.json')))
        if room>0:
            choices=[]
            for path in (DATA/'control-language').glob('*.json'):
                t=path.stem
                if t not in roster or t in eligible or t in done:continue
                x=read(path);texts=x.get('texts') or [];ev=x.get('evidence');g=DATA/'control-tests'/f'{t}.json'
                if not ev or not g.exists():continue
                spec=read(g)
                if not spec.get('repair'):continue
                used=submitted(t);unsent=[s for s in texts if isinstance(s,str) and s.strip()==s and s not in used]
                num=sum((DATA/'control-proposals'/t/f'{key(s)}.json').exists() for s in texts if isinstance(s,str))
                if unsent:choices.append((num,spec['repair']['average_xy_m'],t,unsent[0],x,spec))
            for _,_,t,txt,x,p in sorted(choices,key=lambda a:a[:3])[:min(room,70)]:
                f=DATA/'control-proposals'/t/f'{key(txt)}.json'
                write(f,dict(token=t,text=txt,parent=p['parent'],method='time_specific_control',strategy=x.get('relative_change') or '按官方共同控制实验定位前后段车速或转向并用可见地标表达',evidence=x['evidence'],offline_test=str(DATA/'control-tests'/f'{t}.json')))
                try:submit(t,f)
                except ValueError as exc:
                    if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
        time.sleep(15)
if __name__=='__main__':
    with exclusive(DATA/'control-search.lock',wait=True):main()
