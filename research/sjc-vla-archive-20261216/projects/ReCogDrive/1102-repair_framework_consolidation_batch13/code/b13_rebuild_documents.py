"""User-authorized document reconstruction; immutable experiment receipts remain intact."""
from b13_common import *
import shutil,argparse

DEST=ROOT/'report_rebuild_20261104'

def start():
    DEST.mkdir(parents=True,exist_ok=True)
    for filename in ['REPORT_FINALIZATION.json','REPORT_FINALIZATION_EXTENSIONS.json']:
        target=DEST/('BEFORE_'+filename)
        if not target.exists():shutil.copy2(ROOT/'resources'/filename,target)

def primary():
    start();environment('report_rebuild/primary_completed','v2')
    import b13_finalize_reports as original
    from b13_report import write
    inputs=original.load_inputs();counts=original.numeric_audit(inputs,persist=False)
    audit=DEST/'PRIMARY_NUMERIC_RECHECK.json'
    atomic(audit,dict(status='PASS_ACCEPTED_RESULTS_RECHECK_FOR_DOCUMENT_REBUILD',time=stamp(),counts=counts,
        source_existing_audit=ref(original.DEST/'NUMERIC_ACCEPTANCE.json'),no_models_or_scores_changed=True))
    definitions=[('stage0_sources_and_protocol.html','主方法的来源、初始化与评价口径',original.source_report),
        ('stage1_reproducible_workflow.html','训练课程：从基础权重直接三步',original.course_report),
        ('stage2_strength_and_main_results.html','固定干预力度与正式核心结果',original.strength_report),
        ('stage5_synthetic_rl.html','合成RL续训：预算、验证选模与最终Base',original.rl_report)]
    path=ROOT/'resources/REPORT_FINALIZATION.json';registry=read(path)
    changes=[]
    for filename,title,builder in definitions:
        old=registry['finalized_files'][filename]
        sections=builder(inputs)
        sections.append(('文档重建与复核','<details><summary>本次重建的来源与边界</summary><p>用户确认原doc目录被误删。本页从已经验收的配置、结果数组和研究回执重写，没有重新训练或更改成绩。历史报告SHA与登记保存在<code>'+str(DEST)+'</code>；新文档与旧文档的对应单独记录，不改写原实验验收。</p><p>完整人口数字已重新核对：<code>'+str(audit)+'</code>。IL／v2按用户最新指定采用K8，另文汇报；本页不把旧K10选择追溯改写。</p></details>'))
        artifact=write(filename,title,sections,finalizing=True,notice='本阶段实验已验收；本页为文档丢失后的重建版本。其余计算与报告按各自阶段状态交付。')
        validation=original.validate_html(artifact['path'])
        registry['finalized_files'][filename]=dict(old,artifact=artifact,document_rebuilt=True,
            previous_artifact=old['artifact'],rebuild_numeric_check=ref(audit),
            rebuild_code=ref(Path(__file__).resolve()),HTML_validation=validation)
        changes.append(dict(name=filename,previous=old['artifact'],replacement=artifact,
            accepted_results_unchanged=True))
    registry['time']=stamp();registry['status']='B13_REPORT_ARTIFACT_REBUILD_IN_PROGRESS'
    atomic(path,registry)
    atomic(DEST/'PRIMARY_FOUR_REPORTS.json',dict(status='PASS_FOUR_COMPLETED_STAGE_DOCUMENTS_REBUILT',time=stamp(),
        reports=changes,numeric_check=ref(audit),IL_v2_report_waits_new_K8_transfer_acceptance=True,
        scientific_receipts_not_modified=True))
    print('REBUILT_FOUR_COMPLETED_PRIMARY_REPORTS',[(r['name'],r['replacement']['sha256']) for r in changes],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['primary']);globals()[parser.parse_args().action]()
