"""Document-only metric/score-unit clarification; preserve all original reports and numbers."""
from b13_common import *
import shutil


def main():
    from b13_finalize_reports import validate_html
    base=ROOT/'supplement_20261106_e2e';archive=base/'document_clarity_v1';archive.mkdir(parents=True,exist_ok=False);changes=[]
    for family,title,metric,core in [('IL','IL／v2','ePDMS','D48／K10／λ1.5'),('RL','RL／v1.1','PDMS','原生D48／K8／λ1.5')]:
        receipt=base/'no_scorer_visual_memory'/family/'REPORT_DELIVERY.json';d=read(receipt);path=Path(d['report']['path']);assert ref(path)==d['report']
        old=archive/(family+'_original.html');shutil.copy2(path,old);old_receipt=archive/(family+'_original_receipt.json');shutil.copy2(receipt,old_receipt)
        text=path.read_text();needle=family+'核心：评分分支还需要独立读取视觉吗？';assert text.count(needle)==2
        text=text.replace(needle,title+'核心：评分分支还需要独立读取视觉吗？')
        needle='<h2>完整普通结果</h2>';assert text.count(needle)==1
        text=text.replace(needle,needle+f'<p><b>本页主指标为{metric}，正式参照是{title}的{core}工作流。</b>在当前训练流程下，移除评分分支独立视觉会明显降低普通成绩；原驾驶VLM和三步辅助仍保留前视信息。表中均为三个独立单模型均值，不是集成。</p>')
        path.write_text(text);d.update(report=ref(path),document_only_clarification=dict(time=stamp(),prior_report=ref(old),prior_receipt=ref(old_receipt),changes=['explicit metric and native-core identity','plain-language result lead'],all_numerical_results_and_checks_unchanged=True),HTML_validation=validate_html(path));atomic(receipt,d);changes.append(ref(receipt))
    receipt=base/'candidate_order_check/REPORT_DELIVERY.json';d=read(receipt);path=Path(d['report']['path']);assert ref(path)==d['report'];old=archive/'order_original.html';shutil.copy2(path,old);prior=archive/'order_original_receipt.json';shutil.copy2(receipt,prior);text=path.read_text();needle='<h2>完整TEST的实际核查</h2>';assert text.count(needle)==1
    text=text.replace(needle,needle+'<p>“最大分数误差”指评分器内部用于排序的分数差，<b>不是PDMS／ePDMS分数误差</b>。表末真实分差中，IL使用ePDMS，RL使用PDMS；均按原协议重新计算普通选择。</p>');path.write_text(text);d.update(report=ref(path),document_only_clarification=dict(time=stamp(),prior_report=ref(old),prior_receipt=ref(prior),all_numerical_results_and_checks_unchanged=True,change='distinguish latent ranking score units from actual metric points'),HTML_validation=validate_html(path));atomic(receipt,d);changes.append(ref(receipt))
    atomic(archive/'ACCEPTANCE.json',dict(status='PASS_DOCUMENT_ONLY_METRIC_AND_UNIT_CLARITY',time=stamp(),changes=changes,original_reports_and_receipts_archived=True,all_scientific_arrays_and_checkpoints_unchanged=True),True)
    print('REPORT_METRICS_AND_UNITS_CLARIFIED',flush=True)


if __name__=='__main__':main()
