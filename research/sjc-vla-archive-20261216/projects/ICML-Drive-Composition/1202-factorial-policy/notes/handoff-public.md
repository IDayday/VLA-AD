# 公开 ReCogDrive 与 NAVSIM v2 交接

北京时间 2026-12-02 04:35。节点 `dlcapsaa397jh5ti`。本次交接没有重新提交、暂停或改动任何队列任务。后台 watcher 的日志是 `logs/public_recog/remaining-science-0430.log`。原队列会独立执行，终端会话结束不影响云端作业。

## 已验收，可用于写作

- **Qwen 主种子**。`results/v2/dlc-qwen-test-20261122/acceptance.json`、`results/v2/dlc-qwen-pace-20261122/acceptance.json` 和 `results/v2/recording-test/{cluster-effects.csv,ec-gates.csv,score-ablation.csv,ec-audit.json}`。12,146 个锚点、10,040 对相邻计划、44 个完整采集会话；136 是切分片段数。v2.2 EPDMS 的 RL−IL 为 −3.615 pp，geometry、4s 总路程、归一化进度分别为 +1.212、+0.048、−4.874 pp。EC 变化 −53.735 pp，其中归一化进度主效应 −50.948 pp。每个 gate 均与官方 EC 逐对核过。留下其他 EC gate、只拿掉 jerk gate 时，RL−IL 总分为 +1.112 pp [0.600, 1.625]。完整的替代记分和区间在表内，只作归因。`results/v2/qwen-revision/revision-effects.csv` 记录成对的阈值归一化平方差分解。
- **公开 ReCogDrive，新头部推理、旧冻结视觉缓存**。公开 `owl10` IL/RL 与 InternVL 文件身份见 `results/public_recog/sources.json`。新采样根种子 20261202，同 token 两头共用噪声，16/16 张卡、12,146 锚点、24,292 条轨迹的回执为 `results/public_recog/dlc-public-test/acceptance.json`。两个官方评分目录 `results/public_recog/dlc-score-v{1,2}` 均有 `acceptance.json`、逐场景文件和 `recording-effects.csv`。v1 PDMS 的 RL−IL +4.421 pp [3.520, 5.278]，v2 EPDMS −3.730 [−5.212, −2.261]，EC −56.783 [−62.465, −51.481]。运行时单头锚定钟速相对 RL 在 v1 −0.446、v2 +3.644 pp。公开模型与来源仅使用公开版本，无旧项目预测或私有方法成绩。`results/public_recog/revision-test/{revision-audit.json,revision-effects.csv}` 中 jerk 阈值单位的跨计划变化平方为 +1.879 [1.632, 2.127]，校正变化自身项 +2.115、与 native 的交叉项 −0.236。
- **公开 ReCogDrive，强支撑的纯 pace 交换**。`results/public_recog/dlc-cached-native-pace-v{1,2}/{pace-acceptance.json,native-support.json,chord-sensitivity.csv}`。AAB 保留 IL 的几何与原总弧长，只换 RL 归一化进度；BBA 反向。两端保持、全程不需外推。8 个输出点重新连弦可能短于原始折线，AAB/BBA 平均缩短 0.008/0.094 m。全 12,146 例 AAB−AA、BBA−BB 分别为 v1 +0.692/−0.834、v2 −4.197/+3.753 pp；全 10,040 对 EC −45.936/+42.052 pp。双向连弦缩短均 ≤5 cm 的事后敏感性，v1 9,244 例；v2 同时要求有前驱时前驱也满足，8,717 例总分 −3.805/+3.849 pp、7,117 对 EC −42.644/+42.040 pp。完整区间查同一 CSV。切勿把小连弦子集当总体。两模型原始轨迹直接互换 clock 的绝大多数例子需外推；两项纯 pace 对照才完全在各自原始支持内。

## 已登记，待正式回执

1. `public-recog-raw-joint` 在同一组 16 卡上常驻公开编码器与两个头，从原始 JPEG 和既往四个 ego 状态分别跑 TUNE 的 RL（4,096）及完整 TEST 的 IL、RL（12,146×2）。TUNE 只按时间、会话和 token 选，32 个采集会话，TEST 44 个会话，两者无交集。原有 TUNE 缓存实查 0/17,475。4 个 TEST 锚点上 fresh raw 与旧藏视觉表征有可测的漂移，确切原因未定。DSW 上 fresh repeated hidden 和输出完全一致，目标 DLC 每卡仍须过相同 fresh DSW gate。溯源与通过的数值冒烟见 `src/public_recog/TUNE-PROTOCOL.md`、`results/public_recog/tune-calibration/{frontend-discrepancy.json,dsw-raw-coherent-r2,dsw-joint}`。TUNE/TEST 的新推理统一使用冻结的 Transformers 4.37.0 frontend；报告时务必标清 cached 与 fresh 两套分支。
2. 查看 `results/public_recog/tune-calibration/dlc-joint/{TUNE,TEST}/acceptance.json` 与全部 `gate-*.json`。TUNE 先就绪即可触发 `public-recog-fit-tune`；核验 `results/public_recog/tune-calibration/{fit.json,qwen-matched-fit.json}` 两份 fit 都由 4,096 个 TUNE、32 个会话、3,571 对 0.5s±25ms 配对得到。只有 6 对严格 0.500000s，报告该补充拟合的秩与结果。完整 Qwen 的直接迁移从 `results/calibration/fit-v2/fit.json` 固定读取。不可把 DSW 的两例、重复 Qwen 模板的冒烟产物当正式能力证据。
3. `public-recog-raw-v1`、`public-recog-raw-v2` 用 fresh TEST 对比 `aa,bb,anchored,own_phase,own_unpaired,own_constant,own_reverse,own_actual,qwen_phase,qwen_unpaired,matched_phase,matched_unpaired` 等。核验 `results/public_recog/dlc-raw-score-v{1,2}/{acceptance.json,calibration-binding.json,recording-effects.csv}`。重点分别报告 own_phase−BB、own_phase−own_unpaired、own_phase−anchored，各自与 full-Qwen/同 4,096-anchor Qwen 直接迁移的配对差。原始+各拟合构成单独清晰的比较；模型、前端、采样差异限制跨架构解释力。负结果同样写入论文。
4. `public-raw-native-pace-v1`、`public-raw-native-pace-v2` 的逐轨身份核对与 ≤5 cm 子集见 `results/public_recog/dlc-raw-native-pace-v{1,2}/{pace-acceptance.json,chord-sensitivity.csv}`。需核对 fresh 的四个旧臂每锚与对应 fresh 官方结果吻合、无越界与 XY 端点误差、全体与小连弦子集的分母、44 会话区间。`public-raw-revision` 生成 `results/public_recog/raw-revision-test/{revision-audit.json,revision-effects.csv}`。`public-frontend-sensitivity` 最后生成 `results/public_recog/pipeline-sensitivity/{acceptance.json,pipeline-differences.csv}`，按同一 token 和同一噪声配对比较前端差异。
5. Qwen v2 `v2-qwen-test-seed21`/`v2-qwen-test-seed23` 各 12,146×6；`v2-qwen-navhard-seed22` 5,912 锚点/225 组，`v2-qwen-navhard-recording` 做完整 recording 区间。32 CPU `v2-qwen-robust-backfill` 在 04:35 运行，seed21 全 190 份 raw 已写入，seed23 正在生成。它将两种子与 mixed-seed 临时预汇总写到 `results/v2/robustness-backfill/`，原任务复用原位已校验分片，分别在 `results/v2/dlc-qwen-test-2026112{1,3}` 产生原生正式回执。**混种 EC 必须从不同时间锚的已保存模拟状态重新计算**。不应混合 post-EC CSV。全部最终值核对正式回执。NAVHARD 最终目录 `results/v2/dlc-qwen-navhard-20261122`、`results/v2/recording-navhard`；按官方双阶段组聚合，以原日志 bootstrap。不得把单阶段的无外推界外推成 NAVHARD 的上下界。根团队维护 mixed 与论文结果，基础设施团队维护此唯一 backfill，见 `notes/v2-backfill.md`。

## 恢复时只读检查

```bash
cd /mnt/workspace/ICML-Drive-Composition/1202-factorial-policy
python3 -B src/infra/pool_tasks.py status public-recog-raw-joint public-recog-fit-tune public-recog-raw-v1 public-recog-raw-v2 public-raw-native-pace-v1 public-raw-native-pace-v2 public-raw-revision public-frontend-sensitivity v2-qwen-robust-backfill v2-qwen-test-seed21 v2-qwen-test-seed23 v2-qwen-navhard-seed22 v2-qwen-navhard-recording
tail -2 logs/public_recog/remaining-science-0430.log
ls results/public_recog/tune-calibration/dlc-joint/gate-*.json 2>/dev/null
find results/public_recog/tune-calibration/dlc-joint -name acceptance.json 2>/dev/null | sort
```

```bash
python3 - <<'PY'
import csv, json
from pathlib import Path
root = Path('results/public_recog')
wanted = {'aa','bb','bb_minus_aa','own_phase_minus_bb','own_phase_minus_own_unpaired','own_phase_minus_anchored','own_phase_minus_qwen_phase','own_phase_minus_matched_phase','matched_phase_minus_bb','qwen_phase_minus_bb'}
for ver in ('v1', 'v2'):
    run = root / ('dlc-raw-score-' + ver)
    receipt = run / 'acceptance.json'
    if not receipt.exists():
        print(ver, 'pending')
        continue
    assert json.loads(receipt.read_text())['status'] == 'accepted'
    for row in csv.DictReader((run / 'recording-effects.csv').open()):
        if row['quantity'] in wanted and row['metric'] in ('score','two_frame_extended_comfort'):
            print(ver, *(row[k] for k in ('metric','quantity','mean','low','high','scenes','recordings')))
    pace = root / ('dlc-raw-native-pace-' + ver)
    if (pace / 'pace-acceptance.json').exists():
        print((pace / 'chord-sensitivity.csv').read_text())
PY
```

盲审前，核对 fresh 的最终 receipts、FIT 的输入哈希及拆分、未来信息排除、各区间分母、HUG 的原生控制器结果与实际任务终点，以及正文对于所观察模型和两套前端的适用范围。与 Zhu et al. 在相邻计划、速度波动及其对 Qwen 评分的既有发现明确区分；同模型内的核验性 intervention、有限支持分解、跨模型迁移结果才是此处新增的证据。论文盲审轮次与交付由根团队统一维护，见 `notes/state.md`。本交接未启动盲审或变更节点。

## 恢复执行后正式验收（北京时间 05:55）

- 公开 ReCogDrive 的原图 TUNE/TEST、同样本 Qwen / ReCog 两类系数、两版 27 策略官方重评分、原地双向纯进度交换与 5 cm 子集、jerk 修正分解、与旧视觉缓存的同种子敏感性全部通过。主证据为 `results/public_recog/dlc-raw-score-v{1,2}`、`results/public_recog/dlc-raw-native-pace-v{1,2}`、`results/public_recog/pipeline-sensitivity`；运动学为 `results/motion-quality/public-recog-raw` 和 `results/motion-quality/public-recog-raw-native-pace`。未使用新图像微调视觉编码器，TUNE 拟合参数在测试前固定。
- `paper/sections/raw-frontend.tex` 与 `report/public-final.html` 已写入同前端结果、方法、运动学和局限；旧缓存仅承担前端敏感性。主要数字为自身校准对原 RL 的 ePDMS +1.673，普通与邻帧拟合差 −0.020；同观测的 Qwen 直接迁移 −1.547；单轨迹三次时钟 +3.722。上下界和安全指标见对应正文与结果表。
- Qwen 三个 NAVTEST 种子的原队列正式回执均通过。两种子早期 backfill 与原队列的逐臂指标和协议哈希完全相同。42 项含区间的逐种子对照见 `results/v2/seed-canonical/effects.csv`。双阶段 NAVHARD 全 5,912 锚点、225 组、34 会话的六臂计分与归因均通过，`results/v2/recording-navhard/cluster-effects.csv`，5s 时钟 −4.470 [−6.153, −2.566]、几何 +2.944 [1.148, 4.553]、净差 −1.527 [−3.904, 1.037]。正式的混合种子任务名为 `v2-noise-coupling`。

后续已确认 `results/v2/mixed-seeds/acceptance.json` 正式通过，归档中的四项指标、所有区间与早期 backfill 完全相同。原图分支、Qwen 多种子及 NAVHARD 合计 13/13 份研究验收记录通过。
