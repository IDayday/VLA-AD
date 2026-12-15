# 第四批训练启动记录

四组分别从原始 2 Edge 开始。每个配置目录保存了当次提交的代码和 YAML 副本、文件哈希、队列任务单和启动日志。原始权重的分片哈希与两份官方代码的归档见 [provenance.json](provenance.json)。当前进度由 `python -B code/status.py` 在任务目录读取四台节点的队列回执、训练器步数、最新损失与已发生参数变化的探针。

- DSW 真实样本检查。联合训练在 [第二步](../runs/smoke-g2-r5/update-2.json) 同时改变了视觉、语言和动作层的权重探针。冻结 VLM 加广角拼接的模式在 [第二步](../runs/smoke-g3-r1/update-2.json) 只改变了动作层探针。冻结判断另由全部参数的可训练清单复核。
- 输入对齐。从 16 个训练场景读取两版官方 AgentInput 和缓存的四个平面历史点，位置及航向最大绝对误差均为零。[v1](agentinput-v1.log) · [v2](agentinput-v2.log)
- r1 启动了四组的 16 卡数据并行。在首个优化步之前，PyTorch 数据加载进程向共享 CPFS 路径创建 UNIX 域套接字，出现 `OSError: [Errno 95] Operation not supported`。核实各自的任务和进程归属后退出。四组均未写首步权重更新记录。
- r2 将加载器套接字移到各节点本地的 `/dev/shm/alpamayo-b4/<job>/ipc`。四台节点逐一验证可绑定本地套接字。模型参数、训练清单、图像处理及超参数均沿用 r1，r2 重新加载原始权重。长久保留的检查点都写到任务包 `runs/g*-r2/`。第 50 步及每轮结束保存，初始发布权重也是回退点。

[第 1 组任务单](edge1127-b4-g1-r2/submission.txt) · [第 2 组任务单](edge1127-b4-g2-r2/submission.txt) · [第 3 组任务单](edge1127-b4-g3-r2/submission.txt) · [第 4 组任务单](edge1127-b4-g4-r2/submission.txt)

四组都已从第 50 步检查点继续推进。逐组读回 907 个模型张量的结构、训练器状态、AdamW 优化器、学习率调度状态和 16 个 rank 的随机状态文件。优化器和调度器的步数均为 50。冻结组把所有 VLM 参数与官方 BF16 权重扩展到 FP32 后逐元素比较，670 个张量均相同，动作专家的 237 个张量均已更新。联合组的优化器含 907 个参数张量的状态。

[四组检查点](checkpoint-50.json) · [优化器和调度器读回](optimizer-50.json) · [第 1 组完整冻结校验](g1-frozen-50.json) · [第 3 组完整冻结校验](g3-frozen-50.json) · [第 10 至 40 步吞吐](early-throughput.json)

第 3、4 组后来按用户授权从本页 r2 的第 50 步存档切换为共享缓存 r3。四节点分工、训练耗时、GPU 利用率及回退依据见[缓存实验记录](../cache_opt/README.md)。
