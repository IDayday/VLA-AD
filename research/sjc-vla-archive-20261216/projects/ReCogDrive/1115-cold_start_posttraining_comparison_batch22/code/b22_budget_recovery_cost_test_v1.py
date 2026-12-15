"""Local synthetic queue records; no GPU, scores, actual queue mutations or model selection."""
from pathlib import Path
import importlib.util,json,sys,hashlib,datetime
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE/'code'))
import b22_common_v1 as common
import b22_budget_eligibility_v6 as tested
FIX=BASE/'engineering/budget_recovery_fixture_v1';FIX.mkdir(parents=True,exist_ok=False)
POOL=FIX/'pool';ROOT=FIX/'research';ROOT.mkdir();tested.ROOT=ROOT;tested.POOL=POOL;common.ROOT=ROOT

def put(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d));return p

def when(h):return (datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)+datetime.timedelta(hours=h)).isoformat()

def task(ident,start,end,gpus=16,status='COMPLETE',args=None,archived=False):
 p=put(POOL/('archive' if archived else 'tasks')/(ident+'.json'),dict(argv=args or []))
 put(POOL/'claims'/ident/'STARTED.json',dict(time=when(start),allocation=dict(devices=list(range(gpus)))))
 put(POOL/'results'/(ident+'.json'),dict(time=when(end),status=status))
 put(ROOT/'resources/submissions'/(ident+'.json'),{})
 return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

group='B22-SFT-NAT';slug='b22_sft_nat';args=['--group',group,'--trial','FORMAL_V1','--scope','formal']
old=task('old_formal',0,1,args=args,archived=True,status='FAILED');task('resumed_formal',1,3,args=args)
put(ROOT/'resources/SUPERSEDED_TASKS_V5.json',dict(mapping={'old_formal':'resumed_formal'},records=[dict(old='old_formal',new='resumed_formal',archive=old)]))
task('own_cold',0,.0625);put(ROOT/'resources/INITIAL_TASK_GRAPH_V1.json',dict(routes=[dict(group=group,cold_formal='own_cold')]))
put(ROOT/'manifests/G1_REFERENCE_V1.json',dict(budget_GPU_hours=20))
for index,(u,t,source) in enumerate([(100,.5,'old_formal'),(200,1.5,'resumed_formal'),(300,3.,'resumed_formal')]):
 weights=put(ROOT/f'weights/U{u:08d}_{source}.pt',{'not_real_model':True})
 put(ROOT/f'runs/{group}/FORMAL_V1/formal/checkpoints/U{u:08d}.json',dict(completed_updates=u,time=when(t),weights=dict(path=str(weights))))
 task(slug+f'_formal_TUNE_U{u:08d}_predictions_v1',4+index,4.1+index)
 task(slug+f'_formal_TUNE_U{u:08d}_scores_v2',4.1+index,4.2+index,gpus=0)
put(ROOT/f'runs/{group}/FORMAL_V1/formal/attempts/resumed_formal/COMPLETE.json',dict(completed_updates=300))
tested.main(group)
d=common.read(ROOT/f'selection/{group}/BUDGET_ELIGIBILITY_V1.json');got=[r['cumulative_construction_GPU_hours'] for r in d['points']]
assert all(abs(a-b)<1e-8 for a,b in zip(got,[10.6,28.2,53.8])),got
assert [r['eligible'] for r in d['points']]==[True,True,False]
assert d['first_over_update']==200 and d['read_TUNE_scores']==d['read_TEST_scores']==False
assert d['points'][1]['previous_formal_segments_including_failed']==['old_formal']
assert abs(tested.actual_cost('old_formal')-16)<1e-10
common.ROOT=BASE
out=BASE/'acceptance/BUDGET_RECOVERY_COST_FIXTURE_V1.json'
common.save(out,dict(status='PASS_B22_FAILED_ARCHIVED_FORMAL_COST_NOT_DROPPED',time=common.stamp(),
 fixture=str(FIX),cumulative_GPU_hours=got,first_over_update=200,eligibility=[True,True,False],
 no_score_files_created_or_read=True,read_actual_pool=False,only_fake_queue_records=True,
 source=common.ref(BASE/'code/b22_budget_eligibility_v6.py')))
print('B22_BUDGET_ARCHIVED_FAILED_COST_UNIT_PASS',got,flush=True)
