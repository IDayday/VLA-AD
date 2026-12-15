"""Archive report and append the user-requested training hold, without recomputation."""
from pathlib import Path
import hashlib,json,datetime,re
ROOT=Path('/mnt/workspace/ReCogDrive/1115-cold_start_posttraining_comparison_batch22')
REPORT=ROOT.parent/'doc/work-output/1115-cold_start_posttraining_comparison_batch22/cold_start_comparison.html'
def main():
    old=REPORT.read_text()
    if 'id="user-training-hold"' in old:
        print('USER_HOLD_ALREADY_RECORDED');return
    ack=json.loads((ROOT/'stage3_optimized_sft_v1/resources/SFT_STOP_ACK_V1.json').read_text())
    assert ack['status']=='USER_SFT_STOP_CONFIRMED_OWN_PROCESS_GROUP_EXITED'
    oldsha=hashlib.sha256(old.encode()).hexdigest()
    archive=ROOT/'provenance'/('REPORT_BEFORE_SFT_HOLD_'+oldsha[:16]+'.html')
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():archive.write_text(old)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==oldsha
    before='<b>执行中。</b>本页先固定研究问题、比较边界和已经通过的工程证据。已验收的同预算结果独立发布，未完成路线明确留空；充分训练另行持续，不阻塞预算结果交付。'
    after='<b>训练已按用户要求搁置。</b>已验收的同预算与第二阶段结果保留；两组RL已保存完整状态，SFT及第三阶段相关短测已停止，自动接续已关闭。第三阶段正式优化SFT长训尚未启动，不能视为充分训练完成。'
    assert old.count(before)==1
    section='<section id="user-training-hold"><h2>当前执行状态：训练搁置</h2><p>2026年11月16日，用户先后要求搁置RL与SFT。本批正在运行的SFT相关短测已停止，其任务进程组退出已经核验；正式优化SFT长训尚未启动。已落盘检查点、优化器与随机状态（已有完整快照的路线）、配置、代码和日志均保留，不自动恢复。此前已完成的原始SFT课程及其结果不受影响。</p><p>停止属于用户调度决定，不代表数值失败或充分收敛。节点、公共启动器、填充与利用率监控保留。复核入口：<code>'+str(ROOT/'stage3_optimized_sft_v1/resources/SFT_STOP_ACK_V1.json')+'</code>；RL全状态记录：<code>'+str(ROOT/'resources/USER_RL_PAUSE_DELIVERY_V1.json')+'</code>。</p></section>'
    new=old.replace(before,after).replace('</header>','</header>'+section,1)
    assert new.replace('</header>'+section,'</header>',1).replace(after,before)==old
    REPORT.write_text(new)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    proof=dict(status='REPORT_USER_HOLD_APPLIED_WITH_SCIENTIFIC_CONTENT_UNCHANGED',time=now,report=str(REPORT),SHA256=hashlib.sha256(new.encode()).hexdigest(),prior_archive=str(archive),prior_SHA256=oldsha,only_header_status_and_new_hold_section_changed=True,source_ack=str(ROOT/'stage3_optimized_sft_v1/resources/SFT_STOP_ACK_V1.json'))
    out=ROOT/'acceptance/REPORT_USER_TRAINING_HOLD_V1.json'
    assert not out.exists()
    out.write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k in ['status','report','only_header_status_and_new_hold_section_changed']},ensure_ascii=False))
if __name__=='__main__':main()
