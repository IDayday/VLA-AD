# 外部闭环的分波运行

两个入口保留原封板计划、评测代码、观察、时钟、种子和原生汇总。每一波都在原逻辑 rank 上连续运行完整配对，使用通过验收的同一节点和设备分配。已有回执核对完成后可续跑。波级收据仅包含身份、数量与壁钟。原始回合、物理值和最后评分留在各自的私有运行目录。

## HUGSIM

每个常规波次从每 rank 取连续 10 个完整配对，共 160 对。13 个常规波次和最后 100 对共 2,180 对。实际 16 卡 gate 单对均值 66.0 秒、中位 64.3 秒、最大 156.8 秒，整门 195.3 秒。早期常规波目标 12–20 分钟，需以实际长尾校正。波内复用原 `episode_pair`、两个头的原顺序、完整计划的散列、原模拟与 actor。原始 single 和 16 卡 gate 仅用身份、配对回执和时间作两次复核。 [固定波清单](../cache/zero_wave/hug-full-waves.json) · [第一波提交](../evidence/c3-1202-hug-wave-01-v1-submission.json)

第一波于 12:26 UTC 通过 160 对／16 rank 的全部覆盖检查，执行 728.6 秒（12.14 分钟）。复验沿用配对身份回执。 [第一波验收](../runs/zero_wave_hug_full/waves/wave-01/COMPLETE.json) · [实际壁钟](../runs/zero_wave_hug_full/waves/wave-01/TIMING.json)

W2–W14 已分别提交 16 GPU、62 CPU、370 GiB、优先级 12 的作业。每波依赖上一波的 `hug-wave-NN-ready.json`，该文件经正式队列出入口复验上一波全部原始配对后发布。重试波次可使用新的 JobId 与同一已封存的 coverage 收据路径。最后的纯 CPU 原 verifier 依赖 W14 验收，聚合日志和数值保留在私有运行目录。 [波间收据入口](../src/zero_wave_hug_receipt.py)

全部 14 波完成 2,180 对，累计单波运行壁钟 121.61 分钟，末波 6.28 分钟。保留原优先级 12 的 verifier，同时在相同节点登记字节级同配置的优先级 6 副本。两条提交的验收命令、输入、代码哈希、节点和 W14 依赖一致。原验收锁保证一次计算，后续任务复核已存在的完整回执。[末波覆盖回执](../evidence/zero_wave/hug-wave-14-ready.json) · [优先验收提交](../evidence/c3-1202-hug-wave-full-verify-priority-v1-submission.json)

原全量 verifier 用时 348.05 秒，通过 2,180 对、4,360 回合、436 场景和 16 张不同设备。2026-12-02 18:51:28 UTC 开封。冻结 `front--executed-topk-ensemble--direct-k64` 的原生 HD-Score 为 **0.281706**，同设备同噪声的 ReCogDrive-IL 为 **0.168427**。配对差 **+0.113279**，按 81 个重建做 4,096 次聚类 bootstrap 的 95% 区间为 **[+0.089795, +0.139537]**。对照提升 ≥0.02 达标，绝对分 >0.45 未达，联合门槛未过。指向首次开封固定了原 aggregate 文件哈希。[正式覆盖](../evidence/zero_wave/hug-full-coverage-ready.json) · [原生分项、种子和配对区间](../evidence/zero_wave/hug-opened.json)

| 覆盖域 | 配对数 | 重建数 | ReCogDrive-IL HD | 冻结动作头 HD | 配对差 95% 区间 |
|---|---:|---:|---:|---:|---:|
| KITTI-360 | 565 | 26 | 0.063556 | 0.179278 | [0.073507, 0.159576] |
| nuScenes | 440 | 18 | 0.275111 | 0.396897 | [0.056278, 0.194461] |
| PandaSet | 635 | 15 | 0.193715 | 0.277340 | [0.057723, 0.109840] |
| Waymo | 540 | 22 | 0.161488 | 0.300150 | [0.084597, 0.199586] |

```bash
wave_plan=cache/zero_wave/hug-full-waves.json
wave_sha=$(sha256sum "$wave_plan" | cut -d ' ' -f 1)
bash src/zero_wave_hug.sh run --schedule "$wave_plan" --schedule-sha "$wave_sha" \
  --output runs/zero_wave_hug_full --wave 2

bash src/zero_wave_hug.sh verify --schedule "$wave_plan" --schedule-sha "$wave_sha" \
  --output runs/zero_wave_hug_full
```

`verify` 在 14 波均验收后恢复原全量 rank 回执，调用封板 `zero_hug_run.verify` 统一验收。

## AlpaSim

按当前节点的 gate 用时，默认每 rank 连续一条 clip。每条 clip 保持三个 seed 的顺序和两条臂，常规波 96 回合。54 个常规波次和最后 66 回合共 5,250 回合。gate 每回合均值 IL 208.7 秒、新头 197.5 秒，以此估算每个常规波纯回合约 20.3 分钟，另计两次服务启动和共享读写。同一全量 `RUN.json` 永久保留。worker 的这一份读取在进程内接收当前波窗口，继续使用封板 `worker` 与 `service_stack`，每个 clip 和种子仍写原 rank／臂的目录。 [布局与 worker 读取演练](../evidence/zero_wave/alpa-one-clip-layout-check.json)

原 16 卡 gate 通过后才能生成可运行清单。波次绑定 gate 的已哈希入口及已核对的 26.10 源工作区。每波在原生渲染前复查 ffce3667 checkout 和官方版本解析文件，完整继承 `BUILD_WORKSPACE_DIRECTORY` 和 `GIT_OPTIONAL_LOCKS=0`。若 DSW 或 DLC 回执的 renderer 版本与原验收不符，沿用原验收闭锁。下例使用固定 full plan 与成功双臂 gate。 [版本恢复验收](../evidence/zero_alpa/resolved-version.json)

原 16 卡 gate 已验收 32 回合，队列壁钟为 608.4 秒。55 波的全量清单按同一 gate 环境封存，估计纯回合约 18.51 节点小时，另计服务调度、共享读取和原生验收。 [准入与时长估计](../evidence/zero_wave/alpa-gate-and-wave-readiness.json) · [固定 AlpaSim 波清单](../cache/zero_wave/alpa-full-waves.json)

55 波均已登记为优先级 14 的独立队列任务，沿 16 卡 gate 采用 70 CPU 和 450 GiB。首次自动放行由 CPU 作业在 W1 成功退出后执行。现行验收核对冻结先导、原生 W1 覆盖、同节点成功终态和有效的实测壁钟，然后发布 W2 的 `alpa-wave-01-ready.json`。35–40 分钟保留作起初的用时参考。W2–W55 逐一依赖上一波原生覆盖，队列可在波次边界优先执行科研任务，正常链无需新会话。第 55 波之后运行原始全量验收，验收只对外发布范围回执。[55 波正式队列](../evidence/zero_wave/alpa-queue-registry.json) · [现行自动放行回执](../evidence/c3-1202-alpa-first-wave-continuation-v2-submission.json) · [首次规则的原回执](../evidence/c3-1202-alpa-wave-01-autorelease-v1-submission.json)

现场核对确认全部 55 条正式任务、54 条波间依赖和原 verifier 的最终依赖与提交回执一致。首波工作尚未被队列领取时，自动放行等待三个实际产物。它们分别是 W1 队列成功终态、96 回合原生覆盖回执和 W1 的壁钟用时。先导 32 回合的验收和计时已经锁定。[自动依赖现场核对](../evidence/zero_wave/alpa-automatic-dependency-audit.json)

```bash
python3 -B src/zero_wave_alpa.py prepare --plan configs/formal-controls-v1/alpa.json \
  --gate runs/alpa-control-gate/VERIFIED.json \
  --schedule cache/zero_wave/alpa-full-waves.json --clips-per-rank 1
wave_plan=cache/zero_wave/alpa-full-waves.json
wave_sha=$(sha256sum "$wave_plan" | cut -d ' ' -f 1)
python3 -B src/zero_wave_alpa.py run --schedule "$wave_plan" --schedule-sha "$wave_sha" \
  --output runs/zero_wave_alpa_full --wave 1

python3 -B src/zero_wave_alpa.py verify --schedule "$wave_plan" --schedule-sha "$wave_sha" \
  --output runs/zero_wave_alpa_full
```

全量验收沿用原 `zero_alpa_run.py verify --score`，检查原始 ASL、首帧观察和控制时间轴，并用原 Evaluator 封存全量及逐种子指标。
