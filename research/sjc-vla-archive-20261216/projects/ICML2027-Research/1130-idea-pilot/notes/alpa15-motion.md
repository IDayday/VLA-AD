# Alpamayo 1.5 运动历史复验

从主运动清单的中间间距层冻结 20 个不同重建。公开盐 `icml27-alpa15-motion-recheck-v1` 对原始完整输入做 SHA-256 排序，每个重建只取一个案例。选择过程只读输入清单。20 对已匹配早期原生曝光、自车记录和当前图。三张当前物理相机图像，以及原生 HUGSIM adapter 用广角相机标定裁出的 front tele，均逐像素一致。现有 Qwen 回执的 4 张历史图没有所需的 `t−250 ms`。 [冻结面板](../inputs/world-motion-alpa15/manifest.json) · [CPU 图像预检](../inputs/world-motion-alpa15/cpu-preflight.json)

## 原生时间合同与对照

| 条件 | 请求相对时刻 | 实际像素曝光相对时刻 |
| --- | --- | --- |
| Alpamayo 1.5 的 slow／fast | `−300, −200, −100, 0 ms` | `−500, −250, −250, 0 ms` |
| Alpamayo 1.5 的同帧对照 | `−300, −200, −100, 0 ms` | 明确重复当前曝光，四槽均 `0 ms` |
| Qwen-Drive 原主运动面板 | `−1500, −1000, −500, 0 ms` | `−1500, −1000, −500, 0 ms` |

Alpamayo 1.5 用原 `History.input()` 从 4 Hz 仿真取 10 Hz 请求时刻之前最后一张图。`t−200 ms` 和 `t−100 ms` 因果命中同一张 `t−250 ms` 曝光。补渲染入口使用主运动面板中同一物理场景与同一 ego/actor 状态，只新增这个曝光。两世界的焦点也各重渲染一次，逐像素和现有 t0 对齐，输入只接受通过该核验的补图。最早和当前曝光仍从主面板的已校验 PNG 读取。缺图、原始物理预检失败或重渲染不一致时保留冻结样本与具体失败原因。

三条输入分支是 `slow`、`fast` 和 `repeated_current`。都复用冻结的 4 Hz 自车序列，经原 driver 形成 16 个 10 Hz 自车位姿并传入同一导航文本。当前前视广角、左右视角和派生远摄共用同一组像素。远摄裁剪调用 `simulator.policy_rgb()` 的原标定几何和 OpenCV 缩放。1.5 的物理图像数、全历史跨度及可见信息量与 Qwen 不同。可比较两个模型各自从同帧改成其原生时间输入后的变化。两家族模型具有不同时间窗口时，不能把效果差异单独归因于模型架构。

每个案例预定一个语言随机种子和一个独立的动作随机种子。模型按原生单候选 `ALWAYS_FIRST` 路径运行。动作 flow matching 在独立 RNG 作用域播种，逐分支记录实际进入第一步去噪的 `[1,64,2]` FP32 张量哈希。这样即使各分支生成不同长度推理文本，动作初始噪声也保持一致。输出保留原生 64 个 10 Hz 位姿、发给 HUGSIM 控制器的 8 个 2 Hz 二维点，以及固定自车状态、图像处理和 CoT。CPU 局部物理评估用 `motion_native.py` 的共同协议，取 0.1–5.0 秒轨迹并以同一 4 Hz 跟踪器跑 4 秒接触与路程。原生 6.4 秒轨迹在模型回执中完整保留。

## 运行验收与设备依赖

- CPU 上成功导入原生 Alpamayo 1.5 HUGSIM actor、Transformers 5.17 与原 Qwen3VLProcessor。当前基础镜像为 Python 3.12.3、Torch 2.8.0、CUDA ABI 12.9。驱动 venv 原有 regex 和 NumPy 版本与当前 Transformers/SciPy 不匹配，本入口在本项目的兼容层只读链接已存在的 regex 2026.11.24 与 NumPy 1.26.4。首轮 GPU 加载报离线处理器配置缺项，加入 checkpoint 声明的 Cosmos-Reason2-8B 元数据后复跑通过。它与 Qwen3-VL-2B 两套处理器元数据都来自当前团队已有文件，在项目自己的离线 HF 缓存内使用。 [SDK CPU 回执](../inputs/world-motion-alpa15/sdk-check.json)
- 在真实首个案例，以 slow 和 fast 两个来源独立形成同帧重复输入，16 张展开图像的像素哈希、导航和 16 个自车位姿均一致。CPU 测试实际调用 SDK 流采样器并在每次调用前消耗不同长度的随机数，初始动作噪声 SHA-256 一致。实际单卡按原配置加载后重复两次，输入、CoT 和专家噪声完全一致，64 个 xyz 点的最大偏差为 0 m。 [真实单卡首例](../results/world-motion-alpa15/smoke/m-8f8694992b81-middle.json)
- 团队 checkpoint 在 Alpamayo 原 `with-team-weights-readonly` 的进程私有挂载中核实为 `ro`。Python 字节码关闭，临时、HF、Torch、编译和渲染缓存位于当前任务包。GPU 工作通过显式 `CUDA_VISIBLE_DEVICES` 绑定设备。

```bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
bash src/alpa15_motion_run.sh freeze
bash src/alpa15_motion_run.sh preflight
bash src/alpa15_motion_run.sh sdk-check

# 单卡另行分配后，先做固定首例的物理补渲染和重复输入推理。
case_id=m-8f8694992b81-middle
CUDA_VISIBLE_DEVICES="${ALPA15_DEVICE:?先设置已授权的设备号}" \
  bash src/alpa15_motion_render.sh --cases "$case_id"
CUDA_VISIBLE_DEVICES="${ALPA15_DEVICE:?先设置已授权的设备号}" \
  bash src/alpa15_motion_run.sh infer --cases "$case_id" --smoke
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/alpa15_motion_score.py --cases "$case_id" --smoke

# 首例通过后，沿用同一协议跑冻结面板。
CUDA_VISIBLE_DEVICES="${ALPA15_DEVICE:?先设置已授权的设备号}" bash src/alpa15_motion_render.sh
CUDA_VISIBLE_DEVICES="${ALPA15_DEVICE:?先设置已授权的设备号}" bash src/alpa15_motion_run.sh infer
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/alpa15_motion_score.py
```

20 对均通过补曝光与焦点像素复现，生成 60 条原生轨迹并逐条跨两个世界得到 120 个局部物理结果。单分支推理中位数 1.898 秒。按名义继续行驶距离的百分比点计，1.5 的匹配历史相对最佳固定计划均值 +1.876，中位数 −0.367，6 正、12 负、2 平。相对重复当前图的均值为 +2.335。相同 20 对场景中，Qwen-Drive RL 的匹配历史相对最佳固定计划均值为 −0.191，0 正、3 负、17 平。这些是同场景、不同家族原生时间窗和各自候选计划集的局部结果。 [20 对物理验收](../results/world-motion-alpa15/acceptance.json)
