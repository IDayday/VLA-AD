"""Bind only the explicitly approved replacement after public readiness notification."""
from pathlib import Path
import datetime,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resources/resource_expansion_20261115_v1/replacement_intake'
JOB='dlc1h9na4r4joe5k';NODE=JOB+'-master-0'
POOL=Path('/mnt/workspace/compute-pool/pools/main')
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import atomic,stamp
sys.path.insert(0,'/mnt/workspace/dlc-job-monitor')
from wait_for_jobs import get_job,observation


def read(p):
    for n in range(8):
        try:return json.loads(Path(p).read_text())
        except (OSError,json.JSONDecodeError):
            if n==7:raise
            time.sleep(min(3,.2*2**n))


while True:
    hp=POOL/'nodes'/NODE/'HELLO.json';lp=hp.with_name('LIVE.json')
    if hp.exists() and lp.exists():
        hello=read(hp);live=read(lp)
        assert hello['instance_id']==live['instance_id']==JOB
        assert len(hello['devices'])==16 and all(n=='PPU-ZW810E' for n in hello['gpu_names'])
        assert hello['cpu_count']>=176 and hello['memory_gb']>=1700
        assert not live['tasks'] and not live['unresolved'] and live['status']=='UNBOUND'
        age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(live['time'])).total_seconds();assert age<120
        raw=get_job(os.environ.get('REGION','cn-wulanchabu'),JOB,10);safe=observation(JOB,raw,os.environ.get('PAI_WORKSPACE_ID'))
        safe.update({k:raw[k] for k in ['JobMaxRunningTimeMinutes','GmtCreateTime','GmtRunningTime','GmtFinishTime'] if k in raw})
        assert safe['status'] in ['Running','EnvPreparing','SanityChecking']
        if safe['status']=='Running':
            assert safe['JobMaxRunningTimeMinutes']==4320
            atomic(OUT/'PREFLIGHT.json',dict(status='PASS_APPROVED_REPLACEMENT_PREFLIGHT',time=stamp(),HELLO=hello,LIVE=live,cloud=safe,user_authorization='2026-11-15 explicit five-node expansion message'))
            expires=datetime.datetime.fromisoformat(safe['GmtRunningTime'].replace('Z','+00:00'))+datetime.timedelta(minutes=safe['JobMaxRunningTimeMinutes'])
            reply=subprocess.run(['/mnt/workspace/compute-pool/bin/pool','bind','--job-id',JOB,'--node',NODE,'--reserve-cpus','1','--reserve-mem-gb','1','--expires-at',expires.isoformat()],text=True,capture_output=True,check=True)
            atomic(OUT/'BOUND.json',dict(status='BOUND_APPROVED_REPLACEMENT',time=stamp(),reply=json.loads(reply.stdout),shared_queue_dynamic_claims=True,other_nodes_untouched=True))
            print(json.dumps(dict(event='REPLACEMENT_BOUND',time=stamp(),job=JOB,devices=16)),flush=True);break
    time.sleep(30)
