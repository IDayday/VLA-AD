"""Exercise uneven sixteen-child progress in an isolated DSW CPU fixture."""
from s215_common_v1 import *
import argparse,subprocess
FOLDER=ROOT/'resources/SYNTHETIC_FRONT_CONTEXT_PROGRESS_DSW_V2'

def child(rank):
    total=7215 if rank<10 else 7214
    assert 'COMPUTE_POOL_RUN_DIR' not in os.environ
    folder=FOLDER/f'rank{rank:02d}';folder.mkdir(parents=True,exist_ok=False)
    for done in [32,total]:
        progress(done,total,'unequal_child_total')
        tmp=folder/'LIVE.tmp';tmp.write_text(json.dumps(dict(done=done,total=total)));os.replace(tmp,folder/'LIVE.json')

def main():
    from synthetic_front_context_v2 import child_environment
    sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress as emit
    folder=FOLDER/'isolated_owner';folder.mkdir(parents=True,exist_ok=False)
    os.environ['COMPUTE_POOL_RUN_DIR']=str(folder)
    emit(0,115434,'parent_aggregate');jobs=[]
    for rank in range(16):
        jobs.append(subprocess.Popen([sys.executable,'-B',str(Path(__file__)),'--child',str(rank)],env=child_environment('DSW-CPU-fixture')))
    while any(p.poll() is None for p in jobs):
        assert all(p.poll() in [None,0] for p in jobs)
        done=sum(read(path)['done'] for path in FOLDER.glob('rank*/LIVE.json'))
        emit(done,115434,'parent_aggregate');time.sleep(.1)
    assert all(p.returncode==0 for p in jobs)
    assert sum(read(path)['done'] for path in FOLDER.glob('rank*/LIVE.json'))==115434
    emit(115434,115434,'parent_aggregate')
    save(ROOT/'resources/SYNTHETIC_FRONT_CONTEXT_PROGRESS_DSW_ACCEPTANCE_V2.json',dict(status='PASS_UNEQUAL_16_CHILD_TOTALS_SINGLE_PARENT_PROGRESS',
        original_unequal_totals=[7215]*10+[7214]*6,owner=ref(folder/'PROGRESS.json'),
        all_children_isolated_from_owner_progress=True,no_GPU_needed=True,scientific_network_unchanged=True))
    print('S214_PROGRESS_UNEQUAL_16_CHILD_FIXTURE_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child',type=int);a=p.parse_args();main() if a.child is None else child(a.child)
