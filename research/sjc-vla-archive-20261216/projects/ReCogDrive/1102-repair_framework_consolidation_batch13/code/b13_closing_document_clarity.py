"""Expose already-computed intervals and comparison scope; no scientific recomputation."""
from b13_common import *
import shutil


def main():
    from b13_report import table
    from b13_finalize_reports import validate_html
    sup=ROOT/'supplement_20261106_e2e';archive=sup/'closing_document_clarity_v1';archive.mkdir(parents=True,exist_ok=False);checked=[]
    specs=[('global',sup/'IL_v2_global_center_v2/REPORT_DELIVERY.json'),('scene_pair',sup/'scoring_scene_pair_check/REPORT_DELIVERY.json'),('scene_pair_matched',sup/'scoring_scene_pair_matched_ego_check/REPORT_DELIVERY.json')]
    for kind,receipt in specs:
        d=read(receipt);p=Path(d['report']['path']);assert ref(p)==d['report'];old=archive/(kind+'_original.html');prior=archive/(kind+'_original_receipt.json');shutil.copy2(p,old);shutil.copy2(receipt,prior);text=p.read_text()
        if kind.startswith('scene_pair'):
            rows=[]
            for r in d['checks']:
                if 'three_seed_mean_delta' in r:rows.append([r['family'],f'{r["three_seed_mean_delta"]:+.4f}',f'[{r["session95CI"][0]:+.4f}, {r["session95CI"][1]:+.4f}]'])
            assert len(rows)==2
            needle='<h2>为什么做这个诊断</h2>';assert text.count(needle)==1
            distance=''
            if kind=='scene_pair_matched':
                prep=read(sup/'scoring_scene_pair_matched_ego_check/PREPARATION.json')
                distance=table(['来源选择','状态编码RMSE 中位数','状态编码RMSE 95%分位'],[
                    ['原随机异会话',f'{prep["random_pair_ego_RMSE_quantiles"][1]:.5f}',f'{prep["random_pair_ego_RMSE_quantiles"][2]:.5f}'],
                    ['匹配编码状态',f'{prep["matched_ego_RMSE_quantiles"][1]:.5f}',f'{prep["matched_ego_RMSE_quantiles"][2]:.5f}']])+ '<p>距离是冻结编码向量的RMSE，不是m/s、米或导航分类准确率。</p>'
            addition=distance+table(['分支','三个单模型均值：错配−正确','5000次会话配对95%区间'],rows)+'<p>这些区间对应冻结模型输入错配的压力诊断，不是新训练方案对Base的收益，也不能与移除视觉并重新训练的差值相加。</p>'
        else:
            needle='<h2>只合并修复模式，保持哪些条件</h2>';assert text.count(needle)==1
            addition='<p>三seed均值是三个独立单模型成绩的平均，不是集成。相同场景曝光和轮数下，每场景候选标签数量随K变化；本对照没有声称相同总标签数量或相同FLOPs。该项是全部配对重新拟合一个全局中心，与只保留TUNE最强的一个现成专家分开。</p>'
        text=text.replace(needle,needle+addition);p.write_text(text);d.update(report=ref(p),closing_document_clarification=dict(time=stamp(),prior_report=ref(old),prior_receipt=ref(prior),all_numerical_results_and_checks_unchanged=True,reason='show already-computed confidence intervals and precise budget/one-expert scope'),HTML_validation=validate_html(p));atomic(receipt,d);checked.append(ref(receipt))
    atomic(archive/'ACCEPTANCE.json',dict(status='PASS_CLOSING_DOCUMENT_CLARITY_ONLY',time=stamp(),receipts=checked,all_prior_versions_archived=True,no_scientific_result_or_checkpoint_change=True),True);print('CLOSING_DOCUMENT_CLARITY_PASS',flush=True)


if __name__=='__main__':main()
