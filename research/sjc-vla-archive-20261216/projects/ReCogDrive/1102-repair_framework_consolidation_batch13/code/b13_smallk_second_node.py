"""Narrow admission/rebalancing for the explicitly authorized queued node."""
from b13_common import *
import argparse

BASE=ROOT/'stage4_il_v1_clean/extension_K9_K10_v1/node_replacement_20261105'
JOB='dlc13uh8ujjlcn1n';POD=JOB+'-master-0'


def replace_shared(path,value,before):
    path=Path(path);assert path in [POOL/'REGISTRY.json',W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json']
    tmp=path.with_name(path.name+'.b13_'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');assert sha(path)==before['sha256'];os.replace(tmp,path)


def register(a):
    check_code();assert JOB in read(BASE/'AUTHORIZED_V2.json')['jobs']
    proof=BASE/'nodes'/POD/'PREFLIGHT.json';assert read(proof)['status']=='PASS_B13_SMALLK_REPLACEMENT_NODE_PREFLIGHT'
    folder=BASE/'nodes'/POD;reg=POOL/'REGISTRY.json';before=ref(reg);old=read(reg)
    assert not any(r['pod']==POD for r in old['nodes']);atomic(folder/'BEFORE_REGISTRY.json',old,True)
    node=dict(name='pool_v2_node04_20261105',job=JOB,pod=POD,devices=list(range(16)),admission_path=str(folder/'ADMISSION.json'),
        replacement_of='dlcrxtlhnu3meza6',preflight=ref(proof))
    value=dict(old,nodes=old['nodes']+[node]);replace_shared(reg,value,before)
    scope='replacement_real16_20261105_'+JOB
    original=read(POOL/'tasks/b13_r123_newnode_20261105_real16.json');ident='b13_r127_second_node_real16';args=original['arguments'].copy();args[args.index('--scope')+1]=scope
    original.update(id=ident,arguments=args,allowed_pods=[POD],requires=[need(proof,'PASS_B13_SMALLK_REPLACEMENT_NODE_PREFLIGHT')],priority=0)
    atomic(ROOT/'resources/tasks'/f'{ident}.json',original,True);atomic(POOL/'tasks'/f'{ident}.json',original,True)
    atomic(ROOT/'resources/submissions/r127_second_node_admission.json',dict(time=stamp(),tasks=[ident]),True)
    atomic(folder/'REGISTRATION.json',dict(status='B13_SECOND_AUTHORIZED_NODE_REGISTERED',time=stamp(),before=before,after=ref(reg),node=node,real16_scope=scope),True)
    print('SECOND_NODE_REGISTERED',POD,scope,flush=True)


def gate(a):
    check_code();folder=BASE/'nodes'/POD;reg=read(folder/'REGISTRATION.json');wf=ROOT/'stage4_il_v1_clean/extension_K9_K10_v1/workflow'
    run=wf/'runs/IL_V1_EXT_K10_L15_S20261026'/reg['real16_scope'];old=wf/'runs/IL_V1_EXT_K10_L15_S20261026/real16';checks=[]
    assert read(run/'COMPLETE.json')['engineering_only']
    for epoch in range(1,5):
        path=run/f'epoch{epoch}';d=read(path/'COMPLETE.json');rows=[read(path/f'rank{r:02d}_FINAL.json') for r in range(16)]
        exposed=[read(path/f'rank{r:02d}_EXPOSURE.json') for r in range(16)]
        assert d['calls']==3 and any(t['gradient']>0 for t in d['trace'])
        assert len({r['weights_sha256'] for r in rows})==1 and len({i for r in exposed for i in r['indices']})==32
        assert rows[0]['weights_sha256']==read(old/f'epoch{epoch}/rank00_FINAL.json')['weights_sha256']
        checks.append(dict(epoch=epoch,ranks=16,identical_original_digest=True,unique_global_batch=32))
    admission=folder/'ADMISSION.json';atomic(admission,dict(status='PASS_B13_SMALLK_REPLACEMENT_NODE',time=stamp(),pod=POD,checks=checks,real16=ref(run/'COMPLETE.json'),preflight=ref(folder/'PREFLIGHT.json')),True)
    path=W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json';before=ref(path);effective=read(path)
    assert effective['allowed_pods']==['dlc11mkhsbhzuv63-master-0'];atomic(folder/'BEFORE_POOL_EFFECTIVE.json',effective,True)
    effective=dict(effective,time=stamp(),status='PASS_B13_TWO_SUCCESSORS_ADMITTED',allowed_pods=effective['allowed_pods']+[POD],jobs=effective['jobs']+[JOB],second_admission=ref(admission))
    replace_shared(path,effective,before);print('SECOND_NODE_FULLY_ADMITTED',POD,flush=True)


def rebalance(a):
    check_code();assert read(BASE/'nodes'/POD/'ADMISSION.json')['status']=='PASS_B13_SMALLK_REPLACEMENT_NODE'
    allowed=read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods'];assert len(allowed)==2
    ids=set()
    for path in (ROOT/'resources/submissions').glob('*.json'):ids.update(read(path)['tasks'])
    tasks=[];rows=[];skipped=[]
    for ident in sorted(ids):
        if (POOL/'results'/f'{ident}.json').exists():continue
        source=POOL/'tasks'/f'{ident}.json';d=read(source)
        if d.get('allowed_pods')!=[allowed[0]]:continue
        oldclaim=POOL/'claims'/ident
        try:oldclaim.mkdir(parents=True,exist_ok=False)
        except FileExistsError:skipped.append(ident);continue
        new='b13_r127_two_nodes_'+ident.removeprefix('b13_')
        owner=dict(status='B13_AUTHORIZED_SECOND_NODE_MIGRATION_HOLD',time=stamp(),task=ident,replacement=new,source=ref(source),
            reason='Unclaimed own task cloned to both admitted pods; no in-flight process interrupted')
        # Preserve the old spec and claim; exclusive claiming closes the race
        # with the active resident before the replacement becomes eligible.
        tmp=oldclaim/('OWNER.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(owner,ensure_ascii=False,indent=2)+'\n');os.link(tmp,oldclaim/'OWNER.json');tmp.unlink()
        d.update(id=new,allowed_pods=allowed,required_node_admission='PASS_B13_SMALLK_REPLACEMENT_NODE',authorized_two_node_source=ident)
        atomic(ROOT/'resources/tasks'/f'{new}.json',d,True);atomic(POOL/'tasks'/f'{new}.json',d,True)
        tasks.append(new);rows.append(dict(old=ident,new=new))
    atomic(ROOT/'resources/submissions/r127_two_admitted_nodes_rebalance.json',dict(time=stamp(),tasks=tasks,rows=rows,already_claimed_untouched=skipped,allowed_pods=allowed),True)
    print('TWO_NODE_DYNAMIC_QUEUE_READY',len(tasks),'already_claimed',len(skipped),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','gate','rebalance']);a=p.parse_args();globals()[a.action](a)
