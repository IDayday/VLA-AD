# 第一批执行记录

四组模型使用同一份起始权重和对应配置。实现为物理层保留原参数名，将两遍的计算映射到不同的逻辑 KV 槽。求解器与导出的 8 个路点沿用 Edge 原接口。训练前缀在融合历史轨迹前裁到动作起始标记，flow matching 使用真实轨迹构造连续动作监督。

- 单卡真实训练样本通过单遍动作预测一致性、四组的层执行数、梯度和更新范围检查。[单卡训练记录](dsw-smoke.log)
- 单卡真实评测样本的单遍最终轨迹逐元素复现原始入口。四组在同种子下重复推理一致。[推理一致性](dsw-plan-parity.log)
- 第 3 组初始结构在三条 TUNE 样本上完成 v1 和 v2 双评分。[单卡评测验收](../work/dsw-eval-g3/accepted.json)
- 三个指定的 16 卡节点已绑定计算池，读入起始权重与清单并完成实际设备运算。各节点的任务领取条件包含容器本地登记文件。[节点登记](enrollment/) · [平台初始查询](cloud-initial/)
- 四组正式训练任务已预提交。控制器跟踪多卡冒烟、正式任务和完整评分，消费半轮检查点并逐组判断续训。训练和评测各有队列验收依赖。[调度状态](dispatch/status.json) · [控制器日志](controller.log)
- 三个节点的额外 GPU 占用来自 Candidate4 隔离队列的空闲填充。核对该队列在这三台均为 READY_IDLE 后，通过公共计算池的逐节点命令关闭填充。第 2、3、4 组随后各完成两次 16 卡优化。冷启动冒烟含填充干扰，正式吞吐另按清理后的运行实测。[多卡调用栈](g3-peer-spy.json) · [关闭填充回执示例](candidate4-idle-fill-off-dlcxixhcbhkobgqd.json)
- 使用现有 DSW bridge 的状态目录，按连接 ID 查验三个 Pod。状态均为 Ready，远端接受执行，实际 GPU 查询成功。该 bridge 由其他研究会话共同使用。
- 按用户要求关闭 Candidate4 隔离队列。清点无在途任务和未解决领取，暂停队列，逐节点排空并核对原进程身份，停止三个旧 worker 及隔离队列的利用率采集器，退役三个旧绑定。主计算池按三个现有绑定继续调度，并逐节点恢复空闲填充。保留原队列、任务结果和历史回执用于复查。[旧队列暂停](old-queue-paused.json) · [退役回执示例](old-queue-retired-dlcxixhcbhkobgqd.json) · [主池填充恢复示例](main-queue-fill-restored-dlcxixhcbhkobgqd.json)
- 四组真实 16 卡冒烟各完成 2 次优化。单卡复核半轮存档包含模型、优化器、调度器及训练状态。[训练验收](dispatch/training-accepted.json) · [存档核验](dsw-checkpoint-smoke.log)
- 双评分冒烟在 16 卡节点上使用其中 4 卡，每卡 4 个推理进程，两版评分各使用 16 个工作进程，共用 512 条 TUNE 轨迹。跨单卡与多进程复核的三条轨迹逐元素相同。正式评测使用整节点。三个节点已经依次领取第 1、2、3 组首段训练。[评测验收](dispatch/evaluation-accepted.json) · [首段现场快照](intake-snapshot.json)
