# 原生与外部评测的额度收尾交接

最后核对时间为 2026-12-02 19:52:08 UTC。实际节点为 `dlcapsaa397jh5ti-master-0`。保留所有已提交作业；在单 CPU 槽上，已有高优先级研究正在运行。下列未完成作业随队列接续。

| 工作 | 已验收 | 现行后续 |
|---|---|---|
| 标准 NAVSIM AgentInput | TRAIN-128 和 TUNE-dev 的逐候选审计、TUNE-dev 和确认原生 v1/v2、标准 NavHard 原生 5,912 场景／225 组均通过。NavHard β0 40.9951 → 严格 .005 42.2755，差 +1.2804 [0.0145, 2.5608] 点。 | NAVTEST 12,146 行观测、掩码和两臂预测均 PASS，原生两版作业 p11 等 CPU。冻结标准确认是已满足的开封前置。 |
| World4Scorer 公共四视模型 | DSW 原推理及原始追踪逐元素通过。真实 16 卡 128 请求的原作者 λ0/λ1 通过 r1。全 12,146 请求的四槽独立发令均通过，四槽的四视覆盖均为 12,146。 | 五臂物理重放与原生 v2.2／附加 v1.1 已登记。机制诊断 128 门待 CPU，门过后登记完整机制诊断。五臂评分独立于诊断。首个 CPU replay 的父进程导入失败已由 r1 修复。 |
| ChainFlow-85k | 官方 85k 全 TUNE 与两版原生完成。作者未训练的共同确认集 3,241 行已逐行配对。NAVTEST 和 NavHard 的 DSW 实体推理、数据源交集核查通过。 | 两目标全量四视预检 p12 待 CPU。各自预检通过后按原种子／12 DDIM 接续正式 GPU 波、合并、评分。当前无两目标正式开封回执。 |
| HUGSIM 首版冻结动作头 | 14 波、2,180 对、4,360 回合、436 场景。原 verifier 优先副本通过。HD 从 IL 0.168427 至动作头 0.281706，配对差 +0.113279 [0.089795, 0.139537]。相对门槛达标，绝对 >0.45 未达。 | 原 p12 同源 verifier 可幂等复核，原结果与开封记录已封存。 |
| AlpaSim | 已核验真实 16 卡先导和 55 波任务依赖。W1 已真实领取 16 卡，覆盖收据与实际用时待产出。 | 现行自动续链 v2 从同节点实际成功的 W1 开始核查，并以原格式发布 W2 的 READY。较长但有效的实测时间记录后依然接续。W2–W55 逐波原协议，终次原 verifier PASS 后才可打开结果。 |

[AgentInput 观测、掩码与原生记录](credit_inertia_agentinput.md) · [World4Scorer 执行和独立机制](world4scorer-public.md) · [World4Scorer 全量队列](../evidence/world4scorer-public/full-queue.json) · [ChainFlow 发布与成员](chainflow-85k.md) · [HUGSIM/AlpaSim 续链与验收](zero_wave-handoff.md)
