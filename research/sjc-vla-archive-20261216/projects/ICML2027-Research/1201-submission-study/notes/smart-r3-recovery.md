# SMART r3 数值修复与验收

r2 的 16 个 DLC rank 均在几何证书审计阶段中止。偶数 rank 对应场景 `1a1a559267eb5df8` 的制动候选，失败 actor 为 `2cbfaa316726553b`。奇数 rank 对应真实相机场景 `bd52a40e1b8a5b66` 的 Qwen slot 3，失败 actor 为 `00396c9e0b375f26`。原生 SMART 前向实际执行后，几何校验拦截了矛盾结果，尚未写出证书。读取范围只有 r2 验收日志和两条开发记录，12 条正式锁箱的目标结果未读取。[r2 日志](../results/smart/dlc-rank-smoke-r2/)

## 数值归因

r2 枚举 2,048 个运动 token 时，`expand` 生成的旋转矩阵有零步长批次维。DSW PPU 上的 `torch.bmm` 对该布局返回有限但错误的坐标。同一快照换成连续批次后，首块 XY 与 CPU 完全一致，两个案例的最大航向差为 `1.1920928955078125e-7` rad。SMART 官方的实际采样路径已通过 `repeat` 分配旋转矩阵。修复前实际选中的原生 token 本身保留正确输出，错误发生在候选包络的枚举。

| 场景／actor | r2 最大 X／Y 差（米） | r2 最小 SAT 间距（米） | 连续批次最小 SAT 间距（米） | 首块原生选中 token |
| --- | ---: | ---: | ---: | ---: |
| `1a1a559267eb5df8`／`2cbfaa316726553b` | 172.3125／29 | -1.4162 | 26.5046 | 2006 |
| `bd52a40e1b8a5b66`／`00396c9e0b375f26` | 172.3125／28.25 | -0.8350 | 34.0596 | 1241 |

圆界在两例均给出当前块可排除接触。r2 的 AABB 与 SAT 对损坏的坐标给出可接触，触发审计。连续批次重算后，AABB 与 SAT 均同意圆界。r3 保留原有 SAT 轴和符号、圆界及 AABB 判定、阈值、候选、抽样种子和正式统计口径。它按官方解码方式分配矩阵批次，并在枚举产生非有限值时拒绝继续。[诊断程序](../src/smart/diagnose_r2.py) · [逐块诊断证据](../results/smart/r3-debug/evidence.json) · [r3 解码代码](../src/smart/token_bounds_r3.py)

## 开发记录复核

DSW 在同一张 PPU 上串行重跑原失败的两条记录。控制和视觉各通过全部八项检查，均实测每分支两个五拍刷新，与原版的两个 80 拍预测在已消费轨迹上精确一致。两次刷新中，按原生抽到的 token 查验枚举得到的几何，两条记录的样本精确一致。视觉例的 arm 0／arm 3 分别用时 9.072／2.969 秒。两份回执只证明单卡两条开发记录通过，正式入口另需 16 个实际设备的聚合回执。[控制回执](../results/smart/dsw-rank-smoke-r3/rank-00/ACCEPTED.json) · [视觉回执](../results/smart/dsw-rank-smoke-r3/rank-01/ACCEPTED.json)

离线反例包含真实 ego 盒、actor 形状、有效位、连续锚点和航向，以及 r2、连续批次和 CPU 的实际预测。下面的命令无需重新加载 SMART 权重，按当前设备重新执行同一原生代码本枚举。CPU 运行时设置 `CUDA_VISIBLE_DEVICES=` 与 `SMART_DEVICE=cpu`，故障 PPU 上设置 `CUDA_VISIBLE_DEVICES=0` 与 `SMART_DEVICE=cuda`。CPU 离线重放已通过，两版首块均得出与连续 PPU 修复一致的几何和判定。[CPU 重放回执](../results/smart/r3-debug/replay-cpu.json)

```bash
cd /mnt/workspace/ICML2027-Research/1201-submission-study
env CUDA_VISIBLE_DEVICES=0 SMART_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  bash src/smart/run.sh src/smart/replay_r2_snapshot.py \
  results/smart/r3-debug/1a1a559267eb5df8/arrays-01-2cbfaa316726553b.npz \
  results/smart/r3-debug/bd52a40e1b8a5b66/arrays-01-00396c9e0b375f26.npz
```

| 证据 | SHA-256 |
| --- | --- |
| `results/smart/r3-debug/evidence.json` | `65902c0cfc1a1a7aeedc4a6b989cd5d028d455f0b3bf5a0dd5939f13c8875772` |
| `1a1a559267eb5df8/arrays-01-2cbfaa316726553b.npz` | `ca858cdbdfbf626382a4c5d868860ffb5d0aeb9038f0c803c19c0022fcf80b2d` |
| `bd52a40e1b8a5b66/arrays-01-00396c9e0b375f26.npz` | `876c5f78b7687194bd4b867a615748cc1a29c6f77fc8e0a903dc7c4758586735` |

## DLC 重提入口

两次提交使用同一指定节点标志，由提交人把该节点的已授权 `--label` 加到下面两个命令中。验收在 16 张不同 PPU 上按两条原记录各重复八次，比较同记录的全轨迹哈希。正式入口读聚合回执，核验 16 份逐 rank 回执的 SHA-256 和 r3 版本，之后才运行 12 条锁箱。以下命令提供重提入口，本次修复未提交 DLC 队列。

```bash
T=/mnt/workspace/ICML2027-Research/1201-submission-study
POOL=/mnt/workspace/compute-pool/bin/pool
R3_SMOKE="$T/results/smart/dlc-rank-smoke-r3"
R3_PROTOCOL="$T/env/smart-inputs/formal-density12-protocol-r3.json"
"$POOL" submit --id icml27-smart-dlc-accept-r3 --group icml27 \
  --gpus 16 --cpus 64 --mem-gb 112 --priority 10 --label accelerator=ppu -- \
  '{python}' "$T/src/smart/rank_smoke_r3.py" --output "$R3_SMOKE" --ranks 16
"$POOL" submit --id icml27-smart-density12-r3 --group icml27 \
  --gpus 16 --cpus 64 --mem-gb 112 --priority 10 --label accelerator=ppu \
  --after icml27-smart-dlc-accept-r3 --require-status "$R3_SMOKE/ACCEPTED.json=accepted" -- \
  '{python}' "$T/src/smart/formal_pool_r3.py" --protocol "$R3_PROTOCOL" \
  --output "$T/results/smart/formal-density12-r3" --ranks 16 \
  --smoke-receipt "$R3_SMOKE/ACCEPTED.json"
python3 -B "$T/src/smart/formal_summary.py" "$T/results/smart/formal-density12-r3" --protocol "$R3_PROTOCOL"
```

| 封存文件 | SHA-256 |
| --- | --- |
| `env/smart-inputs/formal-density12-protocol-r3.json` | `c82432170f4aa175d456bec4fb31a43df57855748d1e09e59b93f12ef75f8d67` |
| `src/smart/token_bounds_r3.py` | `4ca4be25e7853e744391321b9411f84036c967d44048136dc55c4b42841d4053` |
| `src/smart/rank_smoke_r3.py` | `a07a8b6badfb935f9d2cfe4c3073de4f6890d2679876237f8187f9392da39c70` |
| `src/smart/formal_r3.py` | `1fcf21bbd9ec2793f1dac056c3f38fd5ee619ffd61c306947817e69c52b1c34e` |
| `src/smart/formal_pool_r3.py` | `38c8f0b79056c585c1c2cf34804f802ca6a4c466ed743ac27176302d6b7489df` |
