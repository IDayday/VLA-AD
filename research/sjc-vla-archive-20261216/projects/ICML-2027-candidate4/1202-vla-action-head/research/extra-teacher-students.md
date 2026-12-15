# 额外公开教师的 TRAIN-only 学生入口

学生使用冻结的发布 Qwen-Drive 单前视 64×2560 表征，部署只包含新训练的单次八姿态动作头。DrivoR 输入轨迹是作者两版权重的原生单轨 8×3。教师的相机、候选、分数和中间特征均不进入学生前向。保守静态教师使用同菜单中最大化 q − .045‖φ(a) − φ(GT)‖ 的动作。所有老师的三个学生臂均采用 .20 GT 和 .80 教师权重。等秩、单阈和普通蒸馏沿已登记的参数。 [研究合同](extra-teacher-contract.md) · [学生入口](../src/extra_teacher_students.py)

## 身份核对

官方 v1 和 v2 的 NAVTEST YAML 各自与任务冻结评测清单按完整 token 和源日志完全一致。作者 103,288 场总集为 1,192 个日志、162 次源录制。NavHard 使用既有正式两阶段组映射，为每个合成二阶段场景取其所属组两条真实原始锚点的源录制。

| 正式身份 | 场景 | 原日志 | 源录制 | 与作者全量 token／日志／录制交集 |
| --- | ---: | ---: | ---: | --- |
| NAVTEST v1 | 12,146 | 136 | 44 | 0／0／0 |
| NAVTEST v2 | 12,146 | 136 | 44 | 0／0／0 |
| NavHard | 5,912 | 76 | 34 | 0／0／0 |

NavHard 共 225 组，包含 450 个真实首阶段锚点和 5,462 个完整的 17 字符合成键。225 组映射到的录制均未出现在作者集合中。两个基准自身共享 367 个真实 token、76 个原日志、34 次源录制。核验只使用身份清单及映射。 [身份回执](../records/extra_teacher_test_identity.json) · [身份核验脚本](../src/extra_teacher_identity.py)

## 工程门与正式资格

真实工程门从已冻结的完整 Qwen TRAIN 内存映射中准确取出六个与原生 DrivoR 验收共同的 token，复用源索引、24 维 aux、特征与 GT。两版教师均依各自发布权重 SHA 与独立原生回执锁定，全部轨迹逐值对齐。工程门内的伙伴在六场范围内取不同日志，256 库用于限制加载规模。正式配方保持原 TRAIN 配对与原 8,192 库。学生仅复用既有 `Corpus.sample`，装载在本分支显式只打开 TRAIN。独立文件打开守卫还阻断了 TUNE、TEST、NAVHARD 路径及既有混合 TRAIN/TUNE 的静态 token 向量，对实际训练入口重复通过。 [访问回执](../records/extra_teacher_train_access_gate.json)

正式准备以 512 TRAIN 单场原生评分回执逐版确认资格，并读取其独立逐命令验收文件复算结果。只有对应版提升至少 1 点且录制自举置信区间下界严格大于 0 的老师进入正式配方。每个选入版还须有 85,813 条完整 TRAIN 原生轨迹及严格校验的逐块回执。若两版均未通过，正式准备退出且不创建学生运行。工程门的六场不用于门槛判断。训练每臂 26,000 步，192 宽 2 层、48 对场景、共同采样器。三个种子全部保留，代表始终为 270781。最终提名按合同固定为合资格的 v2 等秩学生，否则取合资格的 v1 等秩学生。只有末步权重及恢复状态，无开发集选择和预测。

输入绑定记录分片轨迹、汇总数组、教师与 Qwen 权重、合同、冻结代码与 TRAIN 标签指纹。每个试验独立绑定源文件、种子、采样 RNG、分阶段状态和设备类型。全程曝光使用 SHA-256 链跟踪，以便跨进程或设备从最后完成的步恢复，不重算已完成的曝光。多个 GPU 每卡一臂，完成后按种子核查首批标签和全程场景及动作曝光，并保留所有最终权重。绑定正式 Qwen 28.1 GB 表征及 v1 TRAIN 标签的字节散列在正式资源上运行，本轮 DSW 只装载六个工程样本。

## 复核入口

以下在任务包目录执行，复跑以独立目录承载结果。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python

"$PY" -B src/extra_teacher_students.py prepare --profile smoke --out runtime/extra_teacher_recheck_inputs
"$PY" -B src/extra_teacher_students.py train \
  --binding runtime/extra_teacher_recheck_inputs/input-binding.json \
  --out runtime/extra_teacher_recheck_students --trial static-rank-s1 --stop-after 2
"$PY" -B src/extra_teacher_students.py grid \
  --binding runtime/extra_teacher_recheck_inputs/input-binding.json \
  --out runtime/extra_teacher_recheck_students --devices 1
```

在 512 资格回执和对应完整 TRAIN 原生轨迹均到位后，正式资源可以执行以下命令。已完成试验会校验最终权重后跳过，未完成试验按各自恢复步继续。默认原生轨迹导出按版本位于 `runtime/public_planner_teacher/TRAIN-v1` 或 `TRAIN-v2`。

```bash
"$PY" -B src/extra_teacher_students.py prepare --profile full \
  --score-root runtime/public_planner_teacher/value/formal-scores \
  --out runtime/extra_teacher_full_inputs
"$PY" -B src/extra_teacher_students.py grid \
  --binding runtime/extra_teacher_full_inputs/input-binding.json \
  --out runtime/extra_teacher_full_students --devices 16
```

本轮没有提交正式训练、打开项目 TUNE 输入或读取任何测试分。

### 已核验的运行状态

工程门九臂各完成四步。每臂首批及全程场景/动作曝光摘要一致。静态等秩臂在第 2 步写恢复状态、重新启动进程继续，末步 37 个策略张量及完整曝光链与未中断运行逐位相同。真实训练文件审计记录了 26 个允许来源路径，没有命中禁用的项目 TUNE、TEST、NAVHARD 或合并 token 文件。恢复一致性在同张 PPU 上验证，多卡分配入口已准备。 [学生工程回执](../records/extra_teacher_students_dsw.json) · [访问回执](../records/extra_teacher_train_access_gate.json)

512 场、130 录制的资格门已独立复算，每版逐条验证 2,048 个单轨命令。v1 相对预注册参照提高 1.897 点，95% 录制自举区间为 [0.556, 3.232]，通过。v2 下降 2.671 点，区间为 [−4.066, −1.249]，未通过。因此后续正式配方由保守静态与 v1 共 18 臂组成，合同提名 `v1-rank-s1`。目前正式学生训练尚未启动，v1 完整 85,813 轨迹导出是余下的输入依赖。 [资格核验](../records/extra_teacher_train512_qualification.json)
