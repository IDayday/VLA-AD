"""Merge the three sealed windows into one durable hold, without submitting new work."""
from collections import defaultdict
import datetime,sys
from common import *
from batch_edits import freeze
DEST=ROOT/'dlc-run/window-20261214'
def main():
    plan=read(DEST/'plan.json');old=Path(plan['previous_hold']);oldck=read(old/'checkpoint.json')
    complete=list(lines(old/'completed.jsonl'));pending=[];origins={};saved={};receipts=[];aborted=[]
    for node in read(old/'completed-plan.json')['nodes']:
        for e in lines(node['manifest']):origins[e['sample_id']]=node['run']
    for r in lines(old/'saved-cameras.jsonl'):saved[r['camera']]=r
    for i,node in enumerate(plan['nodes']):
        handled=read(DEST/'handled'/(node['id']+'.json'))
        if handled['disposition']['released']!=node['release_after']:raise ValueError('Wrong node disposition')
        root=DEST/'checkpoints'/f'node-{i:03d}';ck=read(root/'checkpoint.json');receipts.append(ck)
        complete+=list(lines(root/'completed.jsonl'));pending+=list(lines(root/'pending.jsonl'))
        origins.update(read(root/'origins.json'));aborted+=list(lines(root/'aborted-inflight.jsonl'))
        for row in lines(root/'saved-cameras.jsonl'):
            previous=saved.get(row['camera'])
            if previous and previous['video_sha256']!=row['video_sha256']:raise ValueError('A preserved video changed')
            saved[row['camera']]=row
    ids=[e['sample_id'] for e in complete+pending]
    if len(ids)!=4074 or len(set(ids))!=4074:raise ValueError('Changed case coverage')
    if sum(len(e['cameras']) for e in complete+pending)!=5869:raise ValueError('Changed camera coverage')
    hold=DEST/'hold';hold.mkdir(exist_ok=True)
    emit(hold/'completed.jsonl',complete);emit(hold/'pending.jsonl',pending)
    emit(hold/'saved-cameras.jsonl',saved.values());emit(hold/'aborted-inflight.jsonl',aborted)
    source=read(Path(plan['previous_collection']));fullgroups=defaultdict(list);donegroups=defaultdict(list)
    for e in complete+pending:fullgroups[e.get('resume_run',origins[e['sample_id']])].append(e)
    for e in complete:donegroups[e.get('resume_run',origins[e['sample_id']])].append(e)
    def pack(groups,name):
        nodes=[]
        for j,(folder,rows) in enumerate(groups.items()):
            manifest=hold/f'{name}-source-{j:02d}.jsonl';freeze(manifest,rows)
            nodes.append(dict(id=f'{name}-source-{j:02d}',run=folder,manifest=str(manifest),sha256=digest(manifest),
                episodes=len(rows),cameras=sum(len(e['cameras']) for e in rows)))
        output=dict(source,nodes=nodes,episodes=sum(n['episodes'] for n in nodes),cameras=sum(n['cameras'] for n in nodes),status='USER_HOLD')
        save_json(hold/(name+'-plan.json'),output)
    pack(fullgroups,'full');pack(donegroups,'completed')
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.common import read as public_read
    pool=Path('/mnt/workspace/compute-pool/pools/main');queue=[]
    for node in plan['nodes']:
        result=public_read(pool/'results'/(node['id']+'.json'))
        if result['status'] not in ['COMPLETE','FAILED','LOST']:raise ValueError('Render task still active')
        queue.append(dict(task=node['id'],status=result['status']))
    atomic_receipt=dict(status='USER_HOLD',resume_authorized=False,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        complete=len(complete),remaining=len(pending),committed_cameras=len(saved),missing_cameras=5869-len(saved),
        new_complete=len(complete)-oldck['complete'],new_cameras=len(saved)-oldck['committed_cameras'],
        partial_cases=sum('resume_run' in e for e in pending),partial_cameras=len(saved)-sum(len(e['cameras']) for e in complete),
        aborted_inflight_samples=len(aborted),pending=str(hold/'pending.jsonl'),saved_cameras=str(hold/'saved-cameras.jsonl'),
        task_results=queue,trained=False,full_quality_acceptance=False,node_checkpoints=receipts)
    save_json(hold/'checkpoint.json',atomic_receipt)
    schedule=read(ROOT/'dlc-run/schedule.json');schedule.update(status='USER_HOLD',active=False,resume_authorized=False,
        hold_checkpoint=str(hold/'checkpoint.json'),held_pending=str(hold/'pending.jsonl'),held_completed_plan=str(hold/'completed-plan.json'),
        collection=str(hold/'full-plan.json'),remaining=len(pending),committed_cameras=len(saved),missing_cameras=5869-len(saved),
        queue_state='WINDOWS_FINISHED_NO_REQUEUE')
    schedule.pop('future_shards',None)
    save_json(ROOT/'dlc-run/schedule.json',schedule);save_json(hold/'schedule.json',schedule)
    text=f'''# 限时续跑已结束，等待用户恢复通知

三个分片均已保存并停止。完整候选 {len(complete)} 条，另有 {atomic_receipt['partial_cases']} 条部分完成；已保存 {len(saved)} 路相机，尚缺 {5869-len(saved)} 路。剩余 {len(pending)} 条在 pending.jsonl，未重新入队。本轮新增完整候选 {atomic_receipt['new_complete']} 条、相机视频 {atomic_receipt['new_cameras']} 路。完整候选尚待全量画面质检和训练装配，不代表已进入训练。

dlcm5crnvab9d4pd、dlc1lm9slngzahc4、dlc1tdyfbfyzmun6 已按本次授权释放；dlch51tsb9i3j45f 保留并恢复公共接单。实际云端回执在 ../releases，保留节点回执在 ../kept-node.json。

下次用户通知后，按届时节点数和 pending.jsonl 重新分片。resume_run 指向必须沿用的原工作目录，保留已有参考裁切和条件哈希；为新部分完成目录建立 pause/continuation.json 白名单，继续使用 resume_node.py / resume_rank.py。完整来源在 completed-plan.json，全体来源在 full-plan.json。aborted-inflight.jsonl 为本次到点尚未提交的镜头，恢复时在原重试预算内登记对应额外尝试。本次没有提交后续生成、质检或训练任务。

旧 7,000 条、所有原始视频、旧分片、输入清单和回执全部保留。整个训练集的最终可用数量和 NavSafe 改善仍需后续验收与实际训练评测确认。
'''
    (hold/'README.md').write_text(text)
    print('FINAL_HOLD',len(complete),len(pending),len(saved),atomic_receipt['new_cameras'],flush=True)
if __name__=='__main__':main()
