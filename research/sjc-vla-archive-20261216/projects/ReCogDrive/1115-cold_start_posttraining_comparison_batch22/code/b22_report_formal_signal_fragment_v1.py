"""Formal-only RL signal prefixes, explicitly separate from outcome quality."""
from b22_common_v1 import *


def fragment():
    rows = []
    details = []
    for group in ['B22-GRPO-NAT','B22-GRPO-BAL']:
        paths = sorted((ROOT/'analysis/rl_signal/formal_snapshots').glob('*/'+group+'/COMPLETE.json'))
        if not paths:
            continue
        path = paths[-1]
        d = read(path)
        assert d['status'] == 'PASS_FORMAL_RL_SIGNAL_PREFIX_ALL_RANKS' and d['world'] == 16
        s = d['overall_exposure_weighted_statistics']
        epoch = d['through_update']/read(ROOT/'configs'/group/'FORMAL_V1.json')['updates_per_epoch']
        rows.append('<tr><td>'+group+'</td><td>'+format(epoch,'.2f')+'</td><td>'+format(d['valid_groups'],',')+'</td><td>'+format(s['reward_SD_mean'],'.4f')+'</td><td>'+format(s['zero_variance_group_fraction']*100,'.2f')+'%</td><td>'+format(s['actual_policy_logprob_gradient_group_fraction']*100,'.2f')+'%</td></tr>')
        by_epoch = ''.join('<tr><td>'+str(r['epoch'])+'</td><td>'+str(r['last_update'])+'</td><td>'+str(r['valid_reward_groups'])+'</td><td>'+format(r['reward_SD_mean'],'.4f')+'</td><td>'+format(r['zero_variance_group_fraction']*100,'.2f')+'%</td><td>'+format(r['actual_policy_logprob_gradient_group_fraction']*100,'.2f')+'%</td></tr>' for r in d['by_epoch'])
        details.append('<details><summary>'+group+'：按训练轮次展开</summary><table><tr><th>名义轮</th><th>截至更新</th><th>奖励组</th><th>组内SD均值</th><th>零方差</th><th>策略logprob反传非零</th></tr>'+by_epoch+'</table><p class="small muted">来源：<code>'+str(path)+'</code>。截止点来自已原子发布的正常检查点；仍在增长的trace以已消费字节前缀SHA记录，而非把不稳定整文件SHA当静态证据。此处不读TUNE／TEST，也不控制训练。</p></details>')
    if not rows:
        return ''
    return '<section id="formal-signal"><h2>正式RL：奖励差异是否真正传入策略分支</h2><p>下表来自正式课程，不是学习率短训。每组奖励对应同一个训练场景的8条rollout，按有效训练曝光汇总；SD使用原生训练奖励尺度，不是ePDMS百分制。当前只到记录的检查点，不把这些前缀当完整训练结论。</p><table><tr><th>路线</th><th>截至名义轮</th><th>有效奖励组</th><th>组内SD均值</th><th>零方差组比例</th><th>策略logprob反传非零组比例</th></tr>'+''.join(rows)+'</table><p>非零logprob反传说明奖励差异传到了策略分支的上游导数，不能直接等同于净参数梯度必然非零，也不保证驾驶质量提升。零方差组仍可能由参考约束产生非零总梯度，独立参数梯度探针及真实TUNE必须分别看。BAL这里按自身训练曝光统计，不能当成自然场景人口比例。</p>'+''.join(details)+'</section>'
