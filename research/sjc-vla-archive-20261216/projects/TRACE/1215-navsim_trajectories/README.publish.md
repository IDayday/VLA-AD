# NAVSIM 原始轨迹

两个来源独立存放，保留作者的文件名、字段、评分与场景划分。目录只含原始数据和索引，无模型权重、传感器数据或评测缓存。

| 来源 | 从哪里读 | 内容 |
| --- | --- | --- |
| [CLOVER](https://github.com/WilliamXuanYu/CLOVER#releases) | [dataset_decoupled_v2_clean.pkl](CLOVER/dataset_decoupled_v2_clean.pkl) | [Google Drive 原件](https://drive.google.com/drive/folders/1oNTv5Pe-naw_i81rqaKk8KIs0VcUqGZ-)，3,964,573,635 字节。 |
| [DriveSTA](https://github.com/Rtwotwo/DriveSTA#dataset-downloads) | [场景目录](DriveSTA/data/trajectories/navtrainval/scenes/) · [场景索引](DriveSTA/manifests/scene_to_shard.csv) | [上游固定版本](https://huggingface.co/Rtwotwo/DriveSTA/tree/792e1a4c6f4be3beb1cdf40bd34342207b16782a)，16 个 Navtrainval 分片与 1 个公共元数据包原样解压。 |

## 读取

- CLOVER 为单个 Python pickle 文件。仅在信任来源并核对哈希后读取。[作者读取代码](https://github.com/WilliamXuanYu/CLOVER/blob/main/navsim/agents/clover/pseudo_expert_utils.py)中的原始记录按 `token` 关联，含 `valid`、`trajectories_relative` 和 `scores` 等字段。发布时未反序列化或改写。
- DriveSTA 在 CSV 中查 `dataset=navtrainval` 和目标 `token`，将 `scene_path` 接到本目录的 `DriveSTA/` 后。示例为 [0002267a294e52a7](DriveSTA/data/trajectories/navtrainval/scenes/train/0002267a294e52a7/)。按[作者示例](https://huggingface.co/Rtwotwo/DriveSTA/blob/792e1a4c6f4be3beb1cdf40bd34342207b16782a/scripts/read_trajectories.py)读取 `candidates.npy`，有效行数见同目录 `ALL_SCORES.json`。轨迹为自车坐标系 x、y 和航向，每 0.5 秒一个点，共 8 点。
- 原始 Navtrainval 索引共有 103,288 个场景，train 85,109，val 18,179。其中 25 个场景带有作者原有的 `SHORTFALL.json` 标记，表示高分候选不足。保留这些场景及其全部原始文件。
- [公共元数据](DriveSTA/data/indexes/)及发布清单沿用上游完整范围，其中包含 SimScale 索引和其他资产的引用。这里只提供 Navtrainval 场景，未下载 SimScale 轨迹分片。压缩包不重复存放。

## 完整性与来源

CLOVER 的 SHA-256 为 `9fefd20ea85b19d3fbfbeaa599d96aac951543fe4f4644b8bb359819a4fbd04a`。DriveSTA 的[分片清单](DriveSTA/manifests/shard_summary.csv)记录压缩包哈希，[逐文件清单](DriveSTA/manifests/shards/)记录解压成员相对于 `DriveSTA/` 的路径、大小及 SHA-256。压缩包自带的[轨迹分片清单](DriveSTA/data/trajectories/navtrainval/manifests/)和[元数据清单](DriveSTA/release_manifests/)均按原路径保留。上游 [SHA256SUMS](DriveSTA/docs/release/SHA256SUMS) 覆盖整个发布仓库，复核本地解压数据请使用逐文件清单。发布时已核对原件及解压成员哈希。

使用前请查阅 [CLOVER](https://github.com/WilliamXuanYu/CLOVER/blob/main/LICENSE)、[DriveSTA 数据说明](https://huggingface.co/Rtwotwo/DriveSTA#checkpoints-and-provenance)和[上游数据条款](../LICENSE)。各项目代码、元数据与第三方数据分别遵循其适用条款。请将派生结果写到自己的项目目录。
