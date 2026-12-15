"""Give scarce replay slots to newly evidenced repairs and successful screens while preserving FIFO capacity."""
import time
from state import DATA,read,write,immutable_request,exclusive
def main():
    while not (DATA/'end-priority').exists():
        ranks=[]
        for path in (DATA/'incoming').glob('*.json'):
            parts=path.stem.split('-')
            if len(parts)<3:continue
            t,n=parts[-2:]
            try:p=immutable_request(DATA/'jobs'/t/n/'request.json')['proposal']
            except FileNotFoundError:continue
            m=p.get('method','manual')
            if 'reopen' in m or m in ('sibling_reference','camera_conditioned_text','grounded_fact_repair'):rank=0
            elif m in ('event_strategy_screen','native_tree_ranked','time_control_context','measured_response_search','equal_length_review',
                        'pooled_response_search','native_image_action_search','measured_corner_search','local_conflict_search',
                        'observable_conditional_plan','native_idiom_correction'):rank=1
            elif m=='event_strategy':rank=2
            else:continue
            ranks.append((rank,path.name,t+'/'+n))
        ranks.sort()
        write(DATA/'priority.json',[v[2] for v in ranks[:100]])
        time.sleep(16)
if __name__=='__main__':
    with exclusive(DATA/'priority.lock',wait=True):main()
