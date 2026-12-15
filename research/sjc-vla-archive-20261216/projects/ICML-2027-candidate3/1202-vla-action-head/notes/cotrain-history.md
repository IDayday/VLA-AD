# 两套独立动作头的历史机制复现

先冻结 [对照协议](cotrain-history-contract.md)，SHA-256 为 `136a7903d43ee91de8a79d5218b969faa14c84eedaa3e37ec5018b63e8f5075f`。使用 85,813 个原 TRAIN 观测的 extra-real 与 synthetic-both 两套四种子成品。原始 1,024 得分逐条保留，原头 1,024 top1 复放检查后才从前 64 重新选。两个头共享合法当前前缀和四帧重建的上一前缀，各自预测上一命令。在线对照只能从实际连续发布的同一分支接收自己先前发出的动作，并在分支头重置。各臂对原生 8×0.5 秒命令，提交 40×0.1 秒标准 LQR 跟踪。

DSW 取四个连续官方 TRAIN 请求，两头的当前和上一命令累计 16 次全 1,024 top1 对照逐项通过，三条真实在线关联，原生 EC 对照通过。两版原生评分均完整接收 56 个候选策略及各 4 条单轨迹。语言推理和动作头 23.1 秒，GPU 分配峰值 5.06 GB。机械门与开发选择隔离。[DSW 工程收据](../evidence/cotrain-history-dsw-v1.json)

开发 1,577 已依次登记 16 卡、CPU 物理／在线图、两版实际原生单轨迹、开发配对选择、条件阶段切换。通过固定门时才自动提交共同确认、NAVTEST 和 NavHard，正式环节只发布覆盖收据，NavHard 要求完整 225 个双阶段组。 [真 16 卡候选](../evidence/c3-1202-cotrain-history-tune-dev-infer-v1-submission.json) · [两版原生](../evidence/c3-1202-cotrain-history-tune-dev-native-v1-submission.json) · [开发选择](../evidence/c3-1202-cotrain-history-dev-selection-v1-submission.json) · [条件阶段切换](../evidence/c3-1202-cotrain-history-formal-dispatch-v1-submission.json)

真 16 卡开发推理已完整验收 1,577 条、两个头、全 1,024 分值与共同 K64，逐行复算原分首选。[多卡证据](../evidence/cotrain-history-dev-inference-v1.json)

[候选生成](../src/cotrain_history.py) · [物理和分支在线](../src/cotrain_history_policy.py) · [评分和固定选择](../src/cotrain_history_report.py)
