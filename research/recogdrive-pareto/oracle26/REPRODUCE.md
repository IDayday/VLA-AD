# 复核与复现

## 可公开复核的部分

运行 `python3 verify.py` 检查分折加权、总数、上界间的关系以及回放一致性。用 Python 3.10 和 NumPy 运行 `python3 test26.py`，对 80 条随机生成的五帧小序列逐一穷举五种选择规则，比较返回路径及最优值。运行时请保留 Python 的断言。

## 全量数据依赖

- [八类多轨迹库](../intentcomplete19/README.md) 的版本为 navtrain8_v1，源归档提交为 `259600d`。对照使用 [V1 分数与高分子集](../pdmscut20/README.md) 的 navtrain8_pdms_v1 和对应的原库逐条 V1 缓存，归档提交为 `04b6b59`。原始 float32 轨迹为 4 秒、2 Hz、8 个位姿。所有分数都按帧等权。
- 需要已授权的 NAVSIM NavTrain 日志、V2.2 metric cache、NuPlan 与该版本的 ReCogDrive 回放环境。使用 2026-12-18 的 gridstart18 快照中的 V2 Log Replay、仿真与评测代码、原始片段清单、gt18 全量原日志回放、labels8_19 来源索引，以及 gridstart18、grow18、recover18、full19、behavior19 和 interact19 的原始生成缓存。快照引用的环境路径需按本地安装解析。代码从本目录的上级目录按原实验名定位这些输入。
- 私有轨迹、日志、逐场景标识、原始分数及逐帧最优索引均留在实验环境中。公开包可验证计算方法和汇总之间的约束。完整回放需要以上私有输入。
- 只使用已有训练数据及 CPU，不训练模型，不读取 NavTest 分数，不调整数据集。V1 输入为前期逐条回放得到的分数，未用 V2 的分项拼装 V1。

## 计算顺序

在带有上述依赖的独立工作目录运行，私有输出位于本目录的 private 下。实验使用 8 核 CPU，按进程限制线性代数线程。各阶段可按以下顺序执行。原运行并行读取独立分片，未改变片段边界。

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B base26.py
python3 -B replay26.py
python3 -B initial26.py
python3 -B collect26.py
python3 -B merge26.py
python3 -B audit26.py
python3 -B edges26.py
python3 -B solve26.py
python3 -B confirm26.py
python3 -B verify.py
python3 -B test26.py
```

1. `base26.py` 对齐 token、偏移和高分掩码，核验高分子集中的全部 V1 缓存。原库和子集共用候选编号。
2. `collect26.py` 按帧与 24 维 float32 轨迹值匹配已有 V2 调整后分项，统一正负零。可同时运行 `reverse.py` 反向读取分片。每个已有候选必须被完整匹配。对缺少 V2 分项的新增轨迹，`replay26.py` 使用相同 V2.2 环境补算。进度分母独立对照每条轨迹与 PDM 参考计划，保留人类惩罚过滤。每个新增场景回放 GT 作为核对，必要时回退逐条重放。
3. `initial26.py` 对其他缓存未覆盖的帧恢复自车状态，使用可信的本地数据文件，检查时间戳与重复状态，对部分帧核对完整反序列化结果。`merge26.py` 验证无重复、无缺失并比对来源重叠的初始状态。
4. `dynamics26.py` 对原始时戳做插值，批量执行 V2 跟踪器和运动模型。`audit26.py` 用完整 GT 序列验证回放与跨帧舒适度，按来源抽查单条 V2 分项。`edges26.py` 计算相邻帧的全部候选组合，对 3.5 秒重叠时段采样的 36 个点计算加速度、加加速度、偏航角速度与偏航角加速度的均方根差。四项阈值来自对应版本的 NAVSIM。阈值附近用原实现重新判断。
5. `solve26.py` 在每个连续片段执行动态规划并回溯。片段第一帧不取跨帧项，缺帧后重新起段。`confirm26.py` 独立抽查五种规则选出的帧对，将两帧的轨迹直接交给 V2 评分及聚合接口。保留 `summary.json` 作为汇总。分块文件支持断点恢复，仅限同一份输入和代码版本。

## 汇总字段

`navtrain` 是整套 NavTrain，`train` 与 `val` 对应配套训练和验证划分。完整片段均位于同一划分中。V1 的 `full`、`high_best`、`full_matched` 是各自候选集合中的逐帧最大值均值。V2 的 `full`、`high`、`matched` 分别为全库、子集、全库限制到子集覆盖帧。在这三项中 `pdms` 按实际选出的 V2 最优路径计算，遇到并列按库中顺序回溯。V2 中的 `pdms_first` 只允许逐帧 V1 满足精确最大值的候选，再求 V2 序列最优。`balanced` 最大化两个百分制分数之和，是一项额外的联合选择对照。

`relaxed` 表示放松共享帧一致性后每对独立取优的 V2 上界。`v1_first_tie_epdms` 表示 V1 同分时只取第一个候选的 V2 得分。`ec` 是有效相邻帧上的通过率。所有得分、通过率为百分制，`checks` 中标为误差的值保留原始单位，分项误差按 0 到 1 计。原始行索引归档于私有 `paths.npz`，各表依次存储候选编号、V2 原分、EC 判定、逐对放宽分与 V1 首个并列项的 V2 原分，EC 为 -1 表示无前帧。
