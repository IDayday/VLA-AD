"""Wait for the exact ChainFlow shard; validate, fill omissions, score locally.

Only the expected timeout (124) may trigger partial recovery; other failures
stop for diagnosis. The task-scoped dispatcher rechecks pod identity, user
pauses and shared GPU headroom before the bounded missing-only inference.
"""
import datetime
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'operations/navhard_baseline_selection_20261125'
RUN=BASE/'chainflow_automatic_recovery_20261125'
SOURCE=BASE/'full_input_export/observations/observations.json'
CACHE=BASE/'full_official_metric_cache_bounded/cache'
PRIOR=BASE/'chainflow_verified_shard0_plus_probe.json'
SHARD=BASE/'chainflow_navhard_full_v1'
PID=232018
PYTHON='/root/miniconda3/envs/navsim/bin/python'


def call(*cmd):
    assert_current_host_allowed()
    print(json.dumps({'exec':list(map(str,cmd))}),flush=True)
    subprocess.run(list(map(str,cmd)),check=True,cwd=ROOT)


def terminal_quiescent(pid,output_path):
    rows=subprocess.check_output(['ps','-eo','pid=,pgid=,stat=,args='],text=True).splitlines()
    for row in rows:
        fields=row.strip().split(None,3)
        if len(fields)<4:continue
        process_id,group,state,command=fields
        if 'Z' in state:continue
        try:
            argv=Path(f'/proc/{process_id}/cmdline').read_bytes().split(b'\0')
            argv=[x.decode(errors='replace') for x in argv if x]
        except (FileNotFoundError,ProcessLookupError):continue
        output_match=any(Path(x).name=='infer_chainflow_navhard_observations.py' for x in argv) and any(
            x=='--output' and i+1<len(argv) and argv[i+1]==str(output_path) for i,x in enumerate(argv))
        if int(group)==pid or output_match:return False
    return True


def assert_current_host_allowed():
    host=os.uname().nodename
    pause=json.loads((ROOT/'operations/RESOURCE_USE_PAUSE_20261125.json').read_text())
    auth=json.loads((ROOT/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json').read_text())
    assert pause['task_root']==auth['task_root']==str(ROOT)
    assert host in auth['allowed_hosts'] and host not in pause['paused_hosts'],f'host not authorized or paused: {host}'


def wait_job(path,expected_pid=None,script_marker=None,launcher_pid_path=None,launcher_out=None,output_path=None):
    # Dispatch returns after starting its launcher, before that launcher has
    # necessarily published the child's first status on the shared filesystem.
    deadline=time.monotonic()+90
    while not path.exists():
        assert_current_host_allowed()
        assert launcher_pid_path is not None and launcher_out is not None
        launcher_pid=int(launcher_pid_path.read_text().strip());proc=Path(f'/proc/{launcher_pid}/cmdline')
        assert proc.exists(),'launcher exited before first child status; inspect logs and existing outputs'
        command=proc.read_bytes().replace(b'\0',b' ').decode(errors='replace')
        assert 'stable_gpu_launcher.py' in command and str(launcher_out) in command
        assert time.monotonic()<deadline,'child status missing for 90s; inspect launcher before any retry'
        time.sleep(2)
    missing=0;unstable=0;terminal_deadline=None
    while True:
        assert_current_host_allowed()
        try:status=json.loads(path.read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            unstable+=1;assert unstable<45,'status missing or incomplete for 90s; inspect before retry';time.sleep(2);continue
        unstable=0;pid=status['pid']
        if expected_pid is not None:assert pid==expected_pid
        if status['state'] in ('done','failed'):
            assert status.get('alive') is False and status.get('returncode') is not None
            assert output_path is not None
            if terminal_quiescent(pid,output_path):return status
            if terminal_deadline is None:terminal_deadline=time.monotonic()+90
            assert time.monotonic()<terminal_deadline,'terminal status but shard process/group remains live; inspect without restart'
            time.sleep(2);continue
        assert status['state']=='running'
        cmdline=Path(f'/proc/{pid}/cmdline')
        if cmdline.exists():
            raw=cmdline.read_bytes().replace(b'\0',b' ').decode(errors='replace')
            assert not script_marker or script_marker in raw
            missing=0
        else:
            missing+=1
            assert missing<6, 'running status but process absent for 90s; inspect manually'
        time.sleep(15)


def gpu_hours(status,commands_path):
    # stable_gpu_launcher terminal status replaces the original running
    # record and omits started_at; the immutable commands log retains it.
    name=re.escape(status['name']);gpu=re.escape(str(status['gpu']));pid=re.escape(str(status['pid']))
    text=commands_path.read_text()
    starts=re.findall(r'^\[([^\]]+)\] name='+name+r' gpu='+gpu+r'$',text,re.MULTILINE)
    pids=re.findall(r'^\[([^\]]+)\] name='+name+r' pid='+pid+r'$',text,re.MULTILINE)
    assert len(starts)==len(pids)==1 and starts[0]==pids[0]
    start=datetime.datetime.fromisoformat(starts[0]);end=datetime.datetime.fromisoformat(status['ended_at']);elapsed=(end-start).total_seconds();assert elapsed>=0
    return elapsed/3600


def assert_sources():
    prepared=json.loads((RUN/'PREPARED_PINS.json').read_text())
    for name,digest in prepared.items():
        checksum=hashlib.sha256()
        with open(name,'rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):checksum.update(chunk)
        assert checksum.hexdigest()==digest,f'changed prepared dependency {name}'
    repo=ROOT/'repos/navsim'
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()=='0a380a9063d7162ec93d0f51e9990ebac585f720'
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip(), 'official scorer checkout changed'
    for path,digest in json.loads((SHARD/'SOURCE_PINS.json').read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,f'changed inference dependency {path}'
    scene=json.loads((BASE/'OFFICIAL_V22_SCENE_ARCHIVE_COMPARISON.json').read_text());assert scene['status']=='passed'
    d=scene['summary']['synthetic_scene_pickles'];assert d['official_members']==d['equal']==5462 and d['different']==d['missing_local']==d['extra_local']==0


def main():
    assert os.uname().nodename=='training-vlawm-tsinghua-zt5-worker-0'
    assert_current_host_allowed()
    assert_sources();prior=json.loads(PRIOR.read_text());assert prior['status']=='passed' and prior['covered_records']==2956
    first=json.loads((SHARD/'status/chainflow_shard_0.json').read_text());assert first['state']=='done' and first['returncode']==0
    second=wait_job(SHARD/'status/chainflow_shard_1.json',PID,'infer_chainflow_navhard_observations.py',output_path=SHARD/'shard_1/predictions');assert_sources()
    shard_summary=SHARD/'shard_1/predictions/summary.json'
    if second['returncode']==0:
        assert second['state']=='done' and json.loads(shard_summary.read_text())['status']=='passed'
    else:
        assert second['state']=='failed' and second['returncode']==124,'non-timeout failure: preserve and inspect, no retry'
        shard_summary=RUN/'terminal_shard1_recovered.json'
        call(PYTHON,ROOT/'tools/recover_terminal_navhard_tail.py','--partial',SHARD/'shard_1/predictions/summary.partial.json','--job-status',SHARD/'status/chainflow_shard_1.json','--source-pins',SHARD/'SOURCE_PINS.json','--exclude-summary',PRIOR,'--output',shard_summary)
    covered=RUN/'verified_covered.json'
    call(PYTHON,ROOT/'tools/merge_verified_navhard_predictions.py','--source',SOURCE,'--summaries',PRIOR,shard_summary,'--output',covered)
    count=json.loads(covered.read_text())['covered_records'];assert 0<count<=5912
    summaries=[covered]
    if count<5912:
        m0=json.loads((BASE/'m0_navhard_full_v1/status/m0_navhard_remaining.json').read_text());assert m0['state']=='done' and m0['returncode']==0
        estimated=gpu_hours(first,SHARD/'commands.log')+gpu_hours(second,SHARD/'commands.log')+gpu_hours(m0,BASE/'m0_navhard_full_v1/commands.log')+0.6+6015/3600
        assert estimated<=10.,f'recovery exceeds working selection ceiling: {estimated}'
        out=RUN/'missing_only';out.mkdir(exist_ok=False)
        command=['timeout','--signal=TERM','--kill-after=15s','6000s',PYTHON,str(ROOT/'tools/infer_chainflow_navhard_observations.py'),'--observations',str(SOURCE),'--output',str(out/'predictions'),'--allocator-cap-gib','12','--exclude-summary',str(covered)]
        (out/'jobs.tsv').write_text('chainflow_missing\t5\t'+shlex.join(command)+'\n');(out/'jobs.tsv').chmod(0o444)
        spec={'hostname':'training-vlawm-tsinghua-zt5-worker-0','gpus':[5],'minimum_free_mb':20480,'allowed_existing_command_paths':[],'out_root':str(out),'resource_sharing_authorization':str(ROOT/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json'),'measured_memory_summary':str(BASE/'chainflow_throughput_probe/predictions/summary.json'),'memory_measurement_scope':'same model/input 93-case measured 5.67GB peak; explicit 12GiB allocator cap; missing records only; 8GiB headroom','maximum_optimizer_updates':0}
        (out/'dispatch.json').write_text(json.dumps(spec,indent=2)+'\n');(out/'BUDGET.json').write_text(json.dumps({'ceiling_gpu_hours':10,'conservative_planned_gpu_hours':estimated,'recovery_wall_limit_seconds':6000,'scope':'baseline selection only'},indent=2)+'\n')
        call(PYTHON,ROOT/'tools/dispatch_prepared_jobs.py',out/'dispatch.json')
        status=wait_job(out/'status/chainflow_missing.json',script_marker='infer_chainflow_navhard_observations.py',launcher_pid_path=out/'launcher.pid',launcher_out=out,output_path=out/'predictions');assert status['state']=='done' and status['returncode']==0
        summary=out/'predictions/summary.json';report=json.loads(summary.read_text());assert report['status']=='passed' and report['expected_records']==5912-count and len(report['records'])==5912-count
        summaries.append(summary)
    assert_sources()
    inputs=BASE/'chainflow_official_local_inputs';score=BASE/'chainflow_official_local_score';assert not inputs.exists() and not score.exists()
    call(PYTHON,ROOT/'tools/assemble_navhard_official_inputs.py','--observations',SOURCE,'--predictions',*summaries,'--cache',CACHE,'--output',inputs)
    call('timeout','--signal=TERM','--kill-after=15s','21600s',ROOT/'tools/run_navhard_official_score.sh',inputs,CACHE,score,'chainflow_navhard_v2')
    valid=json.loads((score/'VALIDATION.json').read_text());assert valid['status']=='passed' and valid['expected_and_valid_scene_count']==5912
    (RUN/'COMPLETED.json').write_text(json.dumps({'status':'passed','coverage':5912,'validation':str(score/'VALIDATION.json'),'used_for_training':False,'limitation':'scene archive byte-verified, original sensor/log provenance not fully byte-verified'},indent=2)+'\n')
    print(json.dumps({'status':'passed','validation':str(score/'VALIDATION.json')}),flush=True)


if __name__=='__main__':main()
