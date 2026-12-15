# 驾驶 pilot 的现有输入资产（只读核验，2026-11-30）

## 优先推荐

1. **自然生成的候选及文字**：Qwen-Drive 第 1 批 SDK 2.0 NAVSIM 推理，`/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-inference/`。每个场景各模型 3 个随机种子，各是独立单候选；不能称作一次联合生成的多候选。每条记录有 token、log、split、seed、时间戳、输入索引、原生 50×3 轨迹、提交的 8×3 轨迹、生成文字和 token。各模型混合作为候选时要注明模型身份。协议及防泄漏约束见 `/mnt/workspace/Qwen-Drive/1126-batch1-baseline/PLAN.md`：使用当前及历史图像、自车状态与导航，未来和评分缓存仅供离线评分。模型自然输出可用作候选，但事后用评分挑选是 oracle，不是可部署选择器。
2. **场景键、log 切分、缓存**：`/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json` 的 `rows` 和 `indices`；包含 token、log_name、frame_index、raw_path、sensor_root、metric_cache，按 global_index 关联 TRAIN/TUNE/TEST。TRAIN 和 TUNE 是内部按 session 划分，TEST 独立。总行数 115434，分别为 85813/17475/12146。不要把数据源 `source_subset=validation` 当作内部 TUNE 标签。评分缓存含未来场景信息，不可输入部署选择器，且 v1 和 v2 缓存不同。
3. **多动作条件未来**：`/mnt/data/multi_future_view/navtrain_diverse8_full_allcosmos_cuda_v1_gpu256/navtrain_diverse8_full_allcosmos_cuda_v1_gpu256/<token>/` 及 `/mnt/data/multi_future_view/navtrain_diverse8_multigt_dense_0p1s_f64_converted/<token>/`。以 token 和 trajectory index 连接。每个场景最多 8 条，是 64 条候选经筛选的结果；视频是 Cosmos 动作条件生成，不能当实测未来或已证实的独立交通响应。**明显未来泄漏**：上游说明 gt_like 按最接近人类未来选择，short 以人类行驶距离为基准；候选质量分数同样不可作为部署输入。即使 fps 行也不能在未审计完整来源和筛选前视作无泄漏模型候选；可用于离线监督和受限 oracle 探索。

## 样例：打通自然候选 → 划分 → 缓存

- `/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-inference/v1-test/00168/predictions.jsonl.gz`，抽查 token `7b5a966f89f35abe`：同 shard 中 IL 和 RL 各 seed 20261121、20261122、20261123 共 6 条，当前时刻 `1633506629700046`，同 log `2021.10.06.07.26.10_veh-52_01245_02064`、frame_index 322；input 记录三视角四历史帧路径和时间戳、16 个历史状态时刻与导航，生成包含 `assistant_text`、`reasoning`、`native_trajectory`、`submitted_trajectory`。
- DATA.json 找到该 token 的 global_index 109198，属于 TEST；对应原始 `/mnt/data/navsim/test_navsim_logs/test/2021.10.06.07.26.10_veh-52_01245_02064.pkl`。v1 缓存实际存在：`/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/navsim/exp/metric_cache/2021.10.06.07.26.10_veh-52_01245_02064/unknown/7b5a966f89f35abe/metric_cache.pkl`；v2 缓存实际存在：`/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/metric_cache_v2/2021.10.06.07.26.10_veh-52_01245_02064/unknown/7b5a966f89f35abe/metric_cache.pkl`。Qwen 已有 v1 分片评分目录 `.../sdk20-rerun/nav-score/v1-test/v1-TEST/scores/`。对于邻帧分析按 log + frame_index/timestamp 排序；仅窗口重叠不证明各预测构成实际闭环轨迹，且必须按 session 切分避免邻帧穿越划分。

## diverse8 样例及覆盖

- token `0000be0b1dc65be3`，log `2021.10.05.06.31.40_veh-52_01598_02013`，frame_index 514，DATA.json global_index 0，内部 TUNE；v1 cache 路径在 DATA.json 中且实际存在。转换目录 `trajectory.json` 给出 8 个 label、selected_indices、gt_like、gt_scores；`gt_trajectories.npy` 为 (8,8,3)，`selected_ego_poses_global.npy` 为 (8,41,3)，`gt_scores.npy` 和 `gt_valid_mask.npy` 各为 (8,)；视频目录有相应 8 个 trajectory_i，单个 `ego_pose.npy` 为 41×3，`cosmos_action.npy` 为 40×9。trajectory_0 的 metadata 标明 `is_human_log=false`、`video_is_observed_gt=false`；这并不消除用于构造和选择候选的人类未来信息。
- 来源 README 记录 103,288 NAVTRAIN 场景中 61 未选出轨迹；本地接收记录报告 103,227 目录、818,660 视频，4 空场景及 4 部分缺视频，103,223 场景具有其预期的视频。旧文件名的 converted 完整覆盖未在本次重扫，需按 `complete.json` 和实际数组过滤；视频可用清单 `/mnt/data/multi_future_view/_diverse8_download_20261103/valid_diverse8_scenes.jsonl`。数字是既有验收记录，不是本次全量扫描。原说明：`/mnt/data/multi_future_view/DIVERSE8_DOWNLOAD_README.md`，上游选择语义在视频根的 `README.md`。

## 交通反应 / 两阶段候选来源

- **SimScale**：`/mnt/data/simscale/dataset/navsim_logs/`、`sensor_blobs/`、`manifests/`，10 个 reaction_pdm / reaction_recovery 分片；历史核验说明 `/mnt/workspace/ReCogDrive/1021-simscale_rl_baseline/README.txt`、`audit.json`。样例同基础 `0a678d2136b35b56` 在 pdm 分片 0–4 有 `-000` 至 `-004`，对应不同合成后缀和同前缀帧 token，提供可配对探索的线索；单靠命名尚不能证明初始状态完全相同或未来交通行为真实独立，应逐帧核对 metadata。历史清单称 384660 个 PKL，为文件数而非唯一原始场景数。抽检 12 帧 = 4 历史 + 8 未来，标准 5 秒 NAVSIM PDMS 不适用；历史观察 4 秒评分为独立口径。未来图像、轨迹仅监督/评测，历史图像及状态才可作为部署侧输入。源数据是否经 GT 辅助构建须查上游方法，当前未知。
- **NAVHARD two-stage**：`/mnt/data/navsim/navhard_two_stage/` 包含 `synthetic_scenes_attributes.csv`、`synthetic_scene_pickles/`、`openscene_meta_datas/`、`sensor_blobs/`；映射及协议见 `/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/NAVHARD_CASES.json` 和该任务 PLAN。CSV 样例 synthetic `304319e2d33586065`、corresponding original `0779c5aaceda51b5`、previous original initial `4a919f7ea2f65200`、pair `e0a147fcabb20fa4c`，还有 log、viewpoint、global_trajectory、4 帧多视角路径。通过显式映射连接阶段，不应直接把合成 token 当原 token；记录的 global_trajectory、后续帧及场景未来属于离线材料。原始和合成两阶段可用于条件变化研究，但是否构成多交通未来及轨迹来源泄漏须另查生成协议，不能仅由 pair_id 得出。NAVHARD 评价按官方两阶段组合，不能与逐场景分数直接混用，缓存亦与单阶段分开。

## 定位与边界

先读工作区 AGENTS、团队/师兄资产索引和 Qwen-Drive、ReCogDrive、Alpamayo 的项目约定与研究导航，再按导航定位第 1 批、1102 NAVSIM v2 和 1021 SimScale；仅查看代表记录、元数据、数组形状与路径存在性，未跑 GPU、未修改其他项目或共享缓存。样本 join 不是全量覆盖验收；下一步选 pilot 前应以 token 去重、按 log/session 复核划分、逐候选核对可见时刻和轨迹来源。需要大规模计算时另按任务授权及公共计算池执行。
