"""Format fixed-pool diagnostics, preserving log weighting and uncertainty."""
from pathlib import Path
import json
base=Path(__file__).resolve().parents[1]
r=json.loads((base/'routing.json').read_text())['metrics']
lines=['# 冻结 Dense4096 的路由诊断','',
       '原 91、137 两键池，每个请求两条，共 16 条。V 只看观测，Q 在完整 16 条上下文中计算。下表随后再掩蔽，未重新分配生成预算。两键先在帧内平均，13 条日志等权，配对重抽 10,000 次。S 按百分制，比例乘 100。表中的上限使用事后真值，不能直接部署。','']
def row(*a):lines.append('| '+' | '.join(map(str,a))+' |')
def head(*a):
    row(*a)
    row(*['---']+['---:']*(len(a)-1))
def num(k):return '%.2f'%r[k][0]
def ci(k):
    x,l,h=r[k]
    return f'{x:.2f} [{l:.2f}, {h:.2f}]'.replace('-','−')
head('每类留一个代表','均值与区间')
for key,title in [('S','原交付 S'),('oracle_S','16 条最高 S'),('winners_oracle','8 个类内 Q 赢家的最高 S'),('winners_minus_flat8','代表上限减全局 Q 前 8 上限'),('local_loss','类内裁剪损失'),('global_loss','代表间选择损失'),('winners_keep1','保留距最优 1 分以内候选'),('winners_keep3','保留距最优 3 分以内候选'),('winners_lost_W90','原有 W90 却全部被删')]:row(title,ci(key))
lines.extend(['','## 先按 V 保留 m 类，再按原 Q 交付一条','',
              '末列的参照是按 Q 保留 2m 条的事后上限。保留率以全池最优为参照，W90 丢失率以全部场景键为分母。',''])
head('m','交付 S','相对不裁剪','剩余上限','裁剪损失','重排损失','保留 1 分内','保留 3 分内','丢失 W90','全局前 2m 上限','上限差')
for n in (1,2,3,4,8):
    name=f'v{n}_'
    row(n,num(name+'S'),ci(name+'delta'),*(num(name+k) for k in ('oracle','prune_loss','rerank_loss','keep1','keep3','lost_W90','flat_oracle')),ci(name+'vs_flat_oracle'))
lines.extend(['','## 八类请求的供给与交付','',
              '编号沿用训练表。执行一致率和 W 按该类两个槽位平均。W90 供给要求至少一条满足条件。选中率为最终全局赢家的类别分布。高估事件为类内赢家预测至少 90 分而实得低于 60 分。V 偏差以类内两条真值均分为参照。Q 偏差以该类赢家真值为参照。',''])
head('请求','执行一致率','W','W90 供给','选中率','最高 S','类内交付','类内损失','高估事件','V 偏差','Q 偏差')
for i in range(8):
    row(i,*(num('request%d_%s'%(i,k)) for k in ('executed','W','W90_available','selected','best','local_delivery','within','high_overestimate','V_bias','Q_winner_bias')))
(base/'ROUTING.md').write_text('\n'.join(lines)+'\n')
