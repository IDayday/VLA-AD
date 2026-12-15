"""Compare an explicitly grounded safety prohibition with the same current positive maneuver."""
import time
from state import DATA,read,write,submit,exclusive
from screen_search import key,acceptance_state
def main():
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        room=150-len(list((DATA/'incoming').glob('*.json')))
        if room>0:
            for f in (DATA/'veto').glob('*.json'):
                t=f.stem
                if t in done:continue
                z=read(f)
                if not z.get('evidence') or len(z.get('paths',[]))<2:continue
                for o in z.get('options',[])[:2]:
                    a=o.get('act','').strip().rstrip('.');b=o.get('forbid','').strip().rstrip('.')
                    if not a or not b or not o.get('why'):continue
                    for idx,txt in enumerate((b+'. '+a+'.',a+'. '+b+'.')):
                        ref=DATA/'veto-proposals'/t/f'{key(txt)}.json';receipt=ref.with_suffix('.sent')
                        if receipt.exists():continue
                        write(ref,dict(token=t,text=txt,method='grounded_action_veto',strategy=o['why'],parent=z['paths'][0],evidence=z['evidence'],
                                       comparison_paths=z['paths'],prohibition=b,alternative=a))
                        try:job=submit(t,ref)
                        except ValueError as ex:
                            if 'duplicate' not in str(ex) and 'target reached' not in str(ex):raise
                            job=str(ex)
                        write(receipt,{'job':job});room-=1
                if room<=0:break
        time.sleep(20)
if __name__=='__main__':
    with exclusive(DATA/'veto-search.lock',wait=True):main()
