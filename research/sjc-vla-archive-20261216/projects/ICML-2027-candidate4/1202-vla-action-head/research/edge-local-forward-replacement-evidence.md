# 源域整轨替换在倒车需求上触发停止条件

只使用冻结回执与真实记录。HUG 的两个共同前缀分支均实际改变加速和转向，KITTI-360 直接参考把随后的八步倒车从5步减至3步，HD-Score相对同阈值硬轨增加0.0082。Waymo 两臂均倒车3步并发生碰撞。KITTI-360 历史回合在分支处和重跑硬轨发出相同控制，后续轨迹分离，因此历史差距不归作单步因果效果。[闭环干预回执](../runtime/edge-evening/hug-control-diagnostic/late-reversal/probe/accepted-reversal-diagnostic.json) · [逐步运动](../runtime/edge-evening/hug-control-diagnostic/late-reversal/probe/motion-audit.json)

| 源面板 | 记录需要倒车 | 仍触发原门 | 触发行有前进高分候选 | 记录向前触发行 ADE 减少，整条 DrivoR / 前进候选 |
|---|---:|---:|---:|---:|
| A 72,075条 | 925 | 316 | 1,221 / 2,252 | 仅审计覆盖 |
| B 6,843条 | 187 | 63 | 107 / 226 | 0.345 / 0.346 m |
| C 6,895条 | 52 | 24 | 57 / 114 | 0.082 / 0.025 m |

B 和 C 两种替换均更改表内全部触发的记录倒车动作，超过登记的零误切换限制。C 的实际前进收益也低于0.10m的确认门。结论为源记录保护停止，未提名外域新动作。已有原轨、有符号重建和非负速重建的双协议分数照旧。新两臂原生任务初次被数据路径隔离检查拦截，只有真实特征检验、实发命令与记录轨迹配对已经完成；两臂的原生驾驶分数没有生成。[停止回执](../runtime/edge-local-forward-replacement/source-stop.json) · [冻结计划](edge-local-forward-replacement.md)

在同一实际倒车记录子组，相对原轨，整条 DrivoR 与前进候选在 B 的平均 ADE 分别变差 0.059、0.068m，C 为 0.085、0.083m。保留有符号速度的重建变化为 −0.004、−0.001m，非负速重建变化为 +0.014、+0.033m。这是用记录未来定义的事后分组。已签非负速 HUG 单臂仍用于观察原生闭环结果。[分组与五条命令签名](../runtime/edge-local-forward-replacement/motion-subgroups.json)
