# Qwen 视觉语言上下文表征（2026-12-01 UTC）

TRAIN/TUNE 已完整导出，**TEST 暂缺，不能用于尚未生成向量的 TEST/128 锁箱**。本次只读取旧预测与表征，不读任何评分、不运行 GPU。

`results/visual-context/TRAIN.npz`、`TUNE.npz` 中 `token` 为 S16 唯一场景键，`embedding` 为 float32 `[N,128]`；顺序按 token 排序，使用时应按 token 连接，不能假设与其他资产顺序相同。TRAIN 85,813、TUNE 17,475，均和源特征表的 token 集逐项相等，向量全部有限。命令 `python -B src/build_visual_context.py` 会重新构建这些文件；运行时 OpenBLAS、OMP、MKL 上限 2 线程。

## 来源及时间边界

来源是 Qwen-Drive `1126-batch1-baseline/work/sdk20-rerun/nav-inference/v1-train/` 的 1,614 个分片，每分片 `representation-index.json` 关联 `representations.safetensors` 的 `h_post_block`，元数据为 VLM sha256 `b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc`、最后层 `-1`、`last_cache_token`，源值 BF16、2560 维。来自视觉、历史状态、导航和 VLM 已生成的 greedy CoT，是动作专家采样前表示；得到它需要付 VLM 处理和文本生成的费用，不是执行模型之前免费的原始观测。

逐条检查 IL 与 RL 的 20261122 主种子 `representation` 指针相同、能在分片索引中解析，所有六条记录输入哈希与场景特征表一致，其他两个种子的指针必须为空；没有将不同种子当成不同的表示样本。各源 tensor 的 VLM、层、位置、dtype 和行列数逐分片检查。原位 BF16 的 16 位比特放在 `source-bf16-bits.npy`，行顺序为 `source-index.sqlite3` 按 token 升序；SQLite 同时保存各 token 的原分片、representation 指针、分片内 row 和输入哈希。它是源值重取/对账索引，不作为模型附加特征。转换通过 bit shift 恢复为 float32 数值，不把整数位型当数值。

## 降维与审计

采用中心化随机 PCA，128 维、iterated_power=3、seed=20261201。以 `feedback_data.session_roles` 在完整 TRAIN 会话集合上确定 proxy 角色；其 23,327 场景中固定随机抽 8,192 条拟合，涉及 33 个完整行程。独立核对拟合 token 全属 proxy；TUNE/TEST 的表示没有用于拟合。`pca.npz` 保存均值、128 个基、各维解释方差与比例、奇异值及抽样 token。128 维在拟合样本上累计解释方差比例约 **91.12%**；不是驾驶表现或对测试集的方差保证。

结果及缺口的机器记录为 `results/visual-context/receipt.json`；源定位与提取代码 `src/build_visual_context.py`。原 BF16 位文件约 529 MB，索引约 35 MB，两个降维矩阵约 55 MB。

## TEST 缺口

逐目录核验 `v1-test` 的 **190/190** 个预测分片都无 `representation-index.json` 和 `representations.safetensors`，主种子 `representation` 为 null。来源 `code/nav_run.py:69–71` 对 TRAIN/TUNE 才开启 hook，项目 PLAN 亦明确只在 TRAIN/TUNE 采集。128 个 fresh 锁箱预测回执只保留生成 token IDs、输入哈希等，不含 hidden 张量；与旧 greedy 文本和输入哈希一致不等价于已经取得 hidden。因而本次不创建假 `TEST.npz`、不将训练向量映射为测试向量。

要完成 TEST，须在可用 GPU 上用原模型及相同输入/文本，以 hook 重放或重新采集每个测试场景末层 last-cache 向量，验证输入哈希、closed-turn token IDs、层和数值精度，再只使用已冻结 `pca.npz` 投影；128 fresh 应额外核对各自新推理的记录。是否与 TRAIN 的 SDK2.0 BF16 表征逐位匹配须通过实际样例验证。当前资源边界为 CPU 提取，本次未进行该推理。
