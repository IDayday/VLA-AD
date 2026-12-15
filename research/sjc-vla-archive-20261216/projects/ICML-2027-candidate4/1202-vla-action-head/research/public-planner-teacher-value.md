# 512 场 TRAIN 教师上限预实验

这是独立的 TRAIN 价值门。两位公开 85k DrivoR 教师和冻结的 `primary-s2` 各自提交实际下发的一条轨迹，在原生 v1 与 v2 单场无 EC 下逐场配对。日志专家仅作背景。教师可见作者四个相机，主头用原冻结的前视输入。训练段结果不能代替测试或强方法评估。[冻结合同](public-planner-teacher-value-contract.md) · [公开教师来源与切分审计](public-planner-teacher.md)

预先冻结面板共 512 场、130 个录制。其中 122 个录制各 4 场，8 个各 3 场。抽样只用原 TRAIN 的身份与 seed `270910`。面板 SHA 为 `e202719b72d1f4f610bc8f3ca7b328bad649d723f168a441012b4af194d22bb7`。两条主要比较是 v1 教师在 v1 PDMS 和 v2 教师在 v2 noEC 上各自减主头。至少一条达到 **+1.0 原生百分点** 且按录制重采样的 95% 下界 **严格大于 0** 才通过。两条均未通过则停止全量。[锁定面板](../runtime/public_planner_teacher/value/panel512.json) · [合同封存](../records/public-planner-teacher-value-contract-lock.json)

## DLC 阶段

在任务包根目录执行。调用前核对已有的 16 卡 `CUDA_VISIBLE_DEVICES`。推理 worker 同时加载两版教师及主头，两位教师共享原生四路 RGB 解码及固定预处理。各自完整前向和原生 top-1 独立进行。CPU 分支另申请 16 核，默认两版本各 8 核。输入分片收齐且校验通过后，CPU 对 512×4 个命令分别做双协议原生仿真和逐条官方 singleton 复核。输出目录要求新建，重试可显式给新目录，面板仍锁在同一 SHA。

```bash
# 1 个真实 16 卡节点
bash src/public_planner_teacher_value_run.sh infer

# 推理成功后，单独的 16 CPU 任务
bash src/public_planner_teacher_value_run.sh score
```

GPU 默认产出 `runtime/public_planner_teacher/value/formal-plans/{candidates.npz,complete.json}`。CPU 默认产出 `runtime/public_planner_teacher/value/formal-scores/{v1,v2,complete.json}`。顶层回执含唯一继续判定、两次预注册比较的均值及配对区间、按录制差值和全部原始分项的散列。它还留两教师的交叉协议成绩和日志专家背景数据。本次工程阶段未提交正式任务。

## 已验收的工程门

先在既有 6 个真实 TRAIN 输入复现作者原生单独预处理。两版的共享 RGB 路径最大轨迹坐标误差均为 0。再从这次已锁面板抽取 6 个等距行。原始日志重建的教师和冻结学生状态最大坐标差为 0。每版在同状态复核 24 条官方 singleton，所有分项最大绝对差为 0。三个合成样例验证了大于阈值且区间下界为正、零提升、低于阈值的判定边界。样本均未用于推断提交价值。正式 16 卡吞吐和 512 场相机覆盖待运行后确认。[工程验收](../records/public-planner-teacher-value-engineering.json) · [独立 CPU 回执](../runtime/public_planner_teacher/value/dsw-scores/complete.json)
