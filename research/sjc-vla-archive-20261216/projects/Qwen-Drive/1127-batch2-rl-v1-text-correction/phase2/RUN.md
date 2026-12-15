# 第二批第二阶段复核

本阶段在同一冻结的 RL / NAVSIM v1.1 TRAIN 环境运行。第一阶段资料是本任务包上一级的 work/；本阶段写入 phase2/work/。从仓库根设置 p=1127-batch2-rl-v1-text-correction/phase2。所有 Python 命令加 -B。

- code/paths.py 固定按一期结果目的抽取的 16 个 scene token，cards/ 给出预先登记的单因素校正和忠于原意的同义对照。每个候选按原始 token 或校正文内容、原生结束符及换行构造 assistant，用一次原生强制生成得到前缀，供三个独立、单候选、原始噪声的动作调用复用。
- 使用项目 1125-qwen_drive_integration/code/run_model.sh 运行 code/service.py，CUDA_VISIBLE_DEVICES=0，QWEN_DRIVE_RUN_CACHE 指向本阶段 work/runtime。四个推理进程和三个并行 CPU 评分进程监听 work/jobs/。先登记 variant=original，对应每个种子的原预测与模拟分项逐一核对，再用 code/register.py 登记诊断与历史主种子未通过的文本。历史主种子已有输出再次核对。每个 job 存完整请求、原生轨迹、八点提交、token、MRoPE、噪声摘要和三份模拟评分。全部计算完成后用 work/stop 正常结束服务；复算已完成的任务不需重开服务。
- code/geometry.py 以 v1 同一评分缓存计算每帧 FL/RL/RR/FR 四角至可行驶区域并集边界的有符号距离，区域内为正；正式 DAC 仍取评分器逐角判定。对可能在同一时刻有多个冲突对象的案例，按原每种子首次责任碰撞时刻识别所有满足评分器责任规则的轨迹 ID，所有改文沿用对应 ID。车体间距为实体多边形最短距离，接触后为零。速度用实际模拟状态，制动开始定义为速度连续三次 0.1 s 采样的差分加速度均小于 −0.2 m/s² 的首次时刻。
- code/analyze.py 按场景和种子配对。指标正方向按卡片固定。横向分量投影到基线航向左法线，按累计行驶路程配准；以原首事件前 0.1 s 的基线路程为锚点，候选未达到该路程时不外推。原生和模拟的最大位移在 0.1–4.0 s 的 40 帧内核对，另在 8 个提交时刻独立核对。
- code/arms.py select 固定探索清单；1、2 登记相应轮次；feedback 输出第一轮本分支的反馈。稿件与父版本在 arms/。code/probe.py 在四个选中正例上执行原文和已验收全文的阳性/阴性对照、原向量回填和 2 层 × 3 位置的独立置换。只在单次推理的内存中使用状态，回执位于 work/probe/。
- 最后运行 code/summarize.py 后用任务包 code/publish.py 生成同一份正式报告。完整第二阶段验收包含三种子配对、前缀位置、原始分项、等预算探索、单位置干预和文件链接复核。
