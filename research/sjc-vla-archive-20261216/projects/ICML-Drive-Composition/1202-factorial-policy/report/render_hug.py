"""Render whole-episode results with the same denominator and physical units for every row."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
arms=[
 ('原监督头','h81-a1','aa'),('原 RL 头','h81-a1','bb'),('RL 路径头＋监督时序','h81-a1','ba'),
 ('RL 路径和行程＋监督节奏','pace81-a1','bba'),('单头实测速三次时钟','clock81-a1','anchored'),
 ('自由初速三次时钟','clock81-a1','free_clock'),('局部速度平滑','clock81-a1','retime'),
 ('拟合时序偏差','calibrated81-a1','phase_rl'),('两头差值投影','projection81-a1','low')]
table=['<div class="scroll"><table><thead><tr><th>提交给控制器的策略</th><th>HD-score</th><th>实际 jerk P95（m/s³）</th><th>实际平均速率（m/s）</th><th>全程无碰撞</th><th>完成路线</th></tr></thead><tbody>']
for label,group,arm in arms:
    p=root/'logs/hug'/group
    if not (p/'executed-motion.json').exists() or not (p/'acceptance.json').exists():continue
    ac=json.loads((p/'acceptance.json').read_text());assert ac['complete']
    hd=[r['score']['hdscore'] for r in ac['receipts'] if r['case']['arm']==arm]
    v=json.loads((p/'executed-motion.json').read_text())['arms'][arm]['full_episode']
    assert len(hd)==v['p95_abs_jerk_mps3']['n']==81
    vals=[label,f'{sum(hd)/81:.3f}',f'{v["p95_abs_jerk_mps3"]["arm_mean"]:.3f}',f'{v["mean_speed_mps"]["arm_mean"]:.3f}',
          f'{round(v["collision_free"]["arm_mean"]*81)}/81',f'{round(v["route_complete"]["arm_mean"]*81)}/81']
    table.append('<tr>'+''.join('<td>'+x+'</td>' for x in vals)+'</tr>')
table+=['</tbody></table></div>',
        '<p>每个策略在相同的 81 个重建初始配置上重新闭环驾驶。左侧 HD-score 按 HUGSIM 官方方案计算；其计划舒适性和预测碰撞检查针对模型提交的轨迹。右侧速率、平顺性、碰撞和路线完成均来自实际仿真状态。单个回合先计算纵向加加速度绝对值的第 95 百分位，再对 81 个回合等权平均。</p>',
        '<p>26 个 KITTI-360 片段对应同一原始车次；18 个 nuScenes 场景对应 14 份日志。按 52 个已知或名义来源组重新抽样，双头时序移植相对原 RL 的执行 jerk 差仍为 −0.329 m/s³，区间 [−0.450, −0.191]。这支持原面板的平顺性结果，无法直接代表所有城市交通场景。</p>']
(root/'report/hug-table.html').write_text('\n'.join(table))
