# SimScale 混训的冻结迁移评估

评估先前封板的 val 与 hold PDM 观测。每个集合各有 512 个原始 TRAIN 父、1,536 个 PDM 观测，分别来自 12 和 22 个互斥源录制。FIT 的 9,216 个 PDM 观测、其他生成器及原始 TUNE/TEST 都不进入本评估。分析对比 `extra_real`、`synthetic_imitation`、`synthetic_native` 与 `synthetic_both` 的全部四个训练种子，使用各自固定第 24 epoch。 [预登记](../evidence/simscale-transfer/registration.json)

推理只读取冻结 `prefix`、`aux` 与动作几何。每个政策对全 1,024 个动作运行原 `CleanHead.decide`，提交一个 8×0.5 秒的真实物理命令。CPU 每场景读取一次合装缓存，同场景重复动作仅原生执行一次。评估用 v2.2 NAVSIM、缓存中的模拟交通回放和 41 个 0.1 秒执行状态。保存原生 `noEC`、NC、DAC、DDC、TLC、EP、TTC、LK、HC，同时保留原始门和未按参考截顶的实际 `D_m`。synthetic 缓存须标记无 human trajectory，两臂均不使用人类覆盖或跨帧 EC。

64 动作诊断另列限菜单政策、全词表实际选择落入该菜单的覆盖率及已观测菜单的真值上限。推理阶段只用历史状态与固定 UID 生成该菜单，评分之后才对照既有 64 候选真值。活跃仿真的全 1,024 决策为主结果。原生动作落入已观测菜单的行逐项核对旧分项与复算。

每个输出政策单独报告两个集合的分数。配对比较以每个固定种子和原始父对齐，同父的三个 PDM 观测先平均，再按源录制整簇重采样。用全体固定种子等权估计差值及区间，保留逐 seed 差值。此分析的分项单位是 0–1，原始距离用米。该协议属于 TRAIN 父上的独立源录制迁移检查，汇报后也不会按 hold 排序选模型。

```bash
python3 -B src/simscale_transfer_eval.py register --output evidence/simscale-transfer/registration.json
python3 -B src/simscale_transfer_eval.py fixture --output evidence/simscale-transfer/fixture
python3 -B src/simscale_transfer_eval.py predict --output runs/simscale-transfer-v1
python3 -B src/simscale_transfer_eval.py score --output runs/simscale-transfer-v1 --workers 48
python3 -B src/simscale_transfer_eval.py analyze --output runs/simscale-transfer-v1
```

正式推理和评分由 DLC 队列执行，须依赖 20k 混训和合装缓存的成功验收。每个原生评分块用固定 UID 和预测签名确认。fixture 使用旧调试权重和任一已有缓存的各一个真实 val/hold 场景，比较原预测入口与原生单轨评分。 [真实小样验收](../evidence/simscale-transfer/fixture/PASS.json)

## 验收结果

16 个冻结政策覆盖全部 3,072 个场景，原生复算和已观测菜单同一动作的分项最大误差为 0。`extra_real` 的 val/hold noEC 分别为 73.57 与 73.45 分。下表为其余配方相对 `extra_real` 的同父、固定种子配对差值，单位为百分点，括号内为按源录制抽样的 95% 区间。[冻结报告](../runs/simscale-transfer-v1/REPORT.json)

| 配方 | val ΔnoEC | hold ΔnoEC |
|---|---:|---:|
| `synthetic_imitation` | +3.14 [2.20, 4.19] | +4.24 [3.41, 5.15] |
| `synthetic_native` | +7.64 [5.97, 8.72] | +9.16 [8.05, 10.21] |
| `synthetic_both` | +9.22 [7.69, 10.03] | +10.49 [9.21, 11.79] |

在 hold，`synthetic_both` 的 NC、DAC 和原始门分别提高 5.66、5.34 与 10.62 个百分点。原始进度差值为 −0.353 m [−0.802, +0.196]，通过安全门后的进度提高 1.214 m [0.772, 1.740]。仅 `synthetic_native` 的原始进度减少 0.734 m [0.569, 0.886]，归一化 EP 减少 3.09 个百分点。该对照适用于原始 TRAIN 父的 PDM 合成观测和冻结回放协议。[训练父留出逐项汇总](../runs/simscale-transfer-v1/REPORT.json)
