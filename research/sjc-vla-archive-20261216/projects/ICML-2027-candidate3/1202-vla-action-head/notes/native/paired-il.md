# 发布版 ReCogDrive-IL 配对复用

发布版 IL 的 checkpoint SHA-256 为 `4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443`。原始存量轨迹使用当前后轴局部坐标，8 个 0.5 秒命令。旧归档的采样根为 `20261008`，每场景的随机种子是 `SHA256(token|root|noise)` 的前八个十六进制字符。这里的 S0–S4 是同一发布头的独立扩散采样。 [输入及原生结果清单](../../evidence/native/baselines/paired-il-coverage.json)

| 配对面板 | 逐场景命令 | 已有同版原生分项 | 该历史前缀 |
| --- | --- | --- | --- |
| TUNE-dev 1,577 | 旧版 S0–S4 | v1.1 S0、v2.2 S0–S4 | 旧版验证过的当前 CAM_F0 VLM 特征缓存 |
| TUNE confirmation 15,859 | 旧版 S0–S4 | v1.1 S0、v2.2 S0–S4 | 同一旧缓存，源录制与 dev 互斥 |
| NAVTEST 12,146 | 旧版 S0–S4；另有 `20261202` 原图 S0 | 两种采样档均有 v1.1 和 v2.2 | 旧冻结特征或近期发布前处理重新编码 |
| NAVHARD 5,912 观测／225 正式组 | 旧档 S0–S4 | v2.2 S0–S4，含各自正式 PCL 权重 | 从官方原始及合成前视图重新编码，进入原始发布头 |

两个 TUNE 面板都由整个日志片段组成，逐 token 切取旧 v2.2 表保留其相邻 EC。新 `20261202` 原图流程的 TUNE 归档是另一份 4,096 场景的校准面板，只推理了 RL。NAVTEST 的同流程 IL/RL 轨迹和两版分项完整。 [旧 TUNE 基线](../../evidence/native/baselines/tune.json) · [新 NAVTEST 预测及版本](../../evidence/native/baselines/navtest-prediction-inventory.json)

发布头和本任务的前视模型共享已核实的 ReCogDrive 2B VLM 权重，并使用当前前视图、四帧历史和路线指令。原始发布头继续使用自身特征编码器，本任务头使用冻结的 8×8 空间池化及全局 token。数字按同场景、同评价器的完整策略比较解释。受控的单模块比较需要在同一输入与采样契约上单独进行。

在本任务包执行以下命令，可复用冻结原始分项。`--native` 目录使用 `score_many.py` 的正式 `summary.json`、`seal.json` 和 CSV。配对集合严格核对冻结清单、版本、哈希与有效性，支持乱序 CSV 行。`--family published` 读取原始归档，`--family fresh-camera` 选 NAVTEST 的后续原图 S0。

```bash
python3 -B src/native/paired_native.py compare --scope navhard --version v2.2 \
  --family published --native evidence/native/FROZEN_FINAL --arms policy-s0 policy-s1 \
  --output evidence/native/baselines/frozen-navhard-pair.json

python3 -B src/native/paired_native.py unpack --scope tune-dev --noise 0 1 2 3 4 \
  --output cache/native/baselines/il-tune-dev
```

`unpack` 只读既有 IL 轨迹。TUNE 和 NAVHARD 使用各 token 的五采样 NPZ 与完成回执，旧 NAVTEST 从五个原始记录目录按 token 读取 JSON。写出的 `inventory.json` 可以直接作为 `score_many.py --predictions` 的清单。全量解包按工作区规程放到 CPU 队列。配对比较按每侧独立平均固定采样，再在相同观测上相减。单阶段按源录制成簇重采样。NAVHARD 在每个组内按各政策和扩散采样自己的官方权重计算两条分支的二阶段均值，与各自配对的一阶段分数相乘后平均。统计重采样 225 个配对组，分别给出最终组成绩及一、二阶段区间。 [存量与工程验收](../../evidence/native/baselines/paired-il-acceptance.json)
