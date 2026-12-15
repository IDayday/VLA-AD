# 六生成器评分来源的文字更正

全套 HUGSIM 补充运行的中文登记笼统写了“各自六分项打分”。正式冻结件逐一绑定了实际权重。271011 使用六分项校准；271012 使用属于该生成器的原生与软标签混合续训评分头；271071 至 271074 各使用其原提案模型的软评分头。每个头先在自己的 64 个候选中选槽。前期面板、正式 436 场和线上 CPU NAVTEST 的策略皆由同一已签名可执行件产生。登记文档原件保留以便核对。

[全量登记原文](edge-six-proposal-hug-exploratory-full.md) · [全量之前锁定的模型、脚本和数据身份](../runtime/edge-target-explore/ensemble-hug-exploratory-full/release.json) · [逐生成器来源](../runtime/edge-external/proposal-ensemble/frozen-policy.json) · [实际提案、筛选与均值实现](../src/edge_external/proposal_ensemble_actor.py)
