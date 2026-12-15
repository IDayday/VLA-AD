# 单比特查询接入

公开输入为去重后的 `states[W,A,H]`。值 −1/0/+1 分别表示该几何格内必无接触、边界不确定、必有接触。输入精确布尔前景时先用 `np.where(F,1,-1)` 编码。历史整表只能来自开发重建且动作和世界的**语义顺序**一致；未对齐的原生随机轨迹用默认公开先验。所有策略共用同一个只读模型，回调只给所问单格的 bit。完整参考表由评分侧隔离。最小独立使用方式如下。

```python
from acquisition_api import build_model, QuerySession

m = build_model(states, eligible=eligible_actions, weights=geometry_weights,
                background_groups=known_groups)  # [A,W]；同一动作内相同值共享B
print(m.metadata)  # 原始H、等价前景签名数、先验分量数

# 同一场景每个策略单独计时，若要报告真实运行时间则每次独立实际调用引擎。
for name in ("local_optimal", "local_fixed", "fixed", "gbs", "ec2", "lookahead", "exhaustive"):
    session = QuerySession(model=m, policy=name)
    while (q := session.next_query()) is not None:
        w, a = q
        bit = oracle(w, a)  # bool或0/1；None表示评分器拒答
        session.observe(w, a, bit)
    assert session.stop()
    labels = session.labels()  # [W,A]，1失败、0通过、−1未决/拒答
    record(name, session.events, labels)
```

- `local_optimal` 对每动作完整局部标签分布做最小期望查询数决策树。不同动作各自更新，禁止相互传输。它与联合策略享有相同初始先验、公开输入与逻辑支持。`local_fixed` 给出对先验误设稳定的逐动作顺序对照。决策过程不接受本场真值。只有开发数据可用于预先冻结 `p_background`、`weights` 或 `historical_tables, empirical_mass`。
- `fixed` 按动作、再按世界检查，用联合证书跳过已确定格。`gbs` 最大化整表类的二元查询熵。`ec2` 实算整表类之间预期被切断的边权。`lookahead` 最小化下一个答案后逐动作最优补全成本的期望。单位测试按全表穷举检查EC²、硬标签和最少证书。
- 可在预算用尽时直接取 `labels()`。联合策略可对一个未定格调用 `witness_pair(w,a)`。返回完整动作标签、前景和各背景组的赋值，以及输入几何索引。若前景输入使用保守外包，见证属于外包模型，要求实际物理坐标时需另用内族检查。
- 不提供 `background_groups` 就采用每动作一个共用B。只有部分世界背景相等时传[A,W]分组，完全没有相等证据时传每列独立编号。任何不适合用物理规则推证的动作置 `eligible[a]=False`。有一次拒答时撤销推断，以直接问完其余格的方式结束，原拒答保留−1。
- 公开 `H` 全部保留。只合并完全相同的整个[W,A]三值签名，先验权重相加。W上限8，局部词数2^W。合并后的H个签名需 O(HA2^W) 存储。EC²以32 MiB为核块目标精确分块，运行时间最坏仍随H平方增长。该目标约束的是核块临时数组，前景和整体Python内存另计。几何极多时可优先计时固定、GBS和逐动作最优；完整基线若过慢应记录实际超时，不可悄悄删除几何。
