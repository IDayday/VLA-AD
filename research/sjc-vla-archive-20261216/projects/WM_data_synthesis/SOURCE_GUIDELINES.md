# WM_data_synthesis 项目约定

本项目处理世界模型合成数据相关的基础设施问题。任务执行、验收和报告遵循[工作区研究项目约定](../AGENTS.md#研究项目约定)。当前研究关注和历史产出见[研究导航](doc/研究导航.md)。

## VACE 条件构造与推理

以下入口来自团队盘上 taoweirun 的工作区，属于共享资产，严格按只读使用。

```text
/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204
```

| 入口 | 用途 |
| --- | --- |
| [使用与条件构造.md](/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204/使用与条件构造.md) | 中文说明，介绍 HDMap、3D 框、对象文本和参考照片的准备，以及推理启动方式。 |
| [local_32.jsonl](/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204/configs/local_32.jsonl) | 实际输入样例，每行一个场景。首行展示如何通过同一个 `track_id` 关联 3D 框、对象描述和参考照片。 |
| [build_cases.py](/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204/code/build_cases.py) | 条件构造脚本，生成逐帧 3D 轨迹、几何 NPZ 和推理清单。 |
| [wan_vace_reference_units.py](/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204/source/diffsynth/pipelines/wan_vace_reference_units.py) | 参考图注入代码，读取照片、调用原生 VACE 条件编码，并按 `track_id` 匹配对象。 |
| [start_local.sh](/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204/code/start_local.sh) | 原实例的本机推理入口，默认处理清单中的全部 32 个场景。 |
| [step-1500.safetensors](/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output/vace_ego_dynamic_projected32_step1500_480p_20261204/initialization/step-1500.safetensors) | 这批推理使用的第 1500 步权重。 |

共享说明、启动脚本和样例清单内部仍引用原实例的挂载路径。复用推理时，在本项目任务包中核对输入路径和运行环境，并把输出指向项目内的可写目录。
