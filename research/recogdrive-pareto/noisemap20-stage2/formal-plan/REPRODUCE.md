# 重做数值核查

在本目录执行 `python -IB verify.py` 可核对公开证据。运行私有复算时沿用[小规模 GRPO](../grpo/REPRODUCE.md)的环境和第 50 轮起点，先准备[第 100 轮读出](../value/README.md)、原始训练折和本机按原帧顺序写入的 `FEATURE_LOCAL`。使用本阶段 [互斥设备脚本](../runtime/single_device.sh) 配置 `$R/code/single_device.sh`。实际设备应按任务占用重新分配。ML 是独立私有输出，W 是第 50 轮试验目录。需 Linux 共享内存、Unix 域套接字、可用的 PPU 环境和保持断言的 Python。先核对有效 CPU 数量和空闲显存。

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
: "${S2:?}" "${P1:?}" "${FEATURE_LOCAL:?}" "${R:?}" "${ML:?}" "${W:?}"
cd "$S2/formal-plan/code"
export PYTHONPATH="$PWD:$PYTHONPATH"
export GCACHE="$FEATURE_LOCAL" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ML"
python -B formal_data.py
for arm in A B D0; do
    bash "$R/code/single_device.sh" 6 nice -n 6 python -Bu post_train.py "$ML/numerics" "$arm" 50 4 --mode parity
    python -Bu local_group.py "$ML/local4" "$arm" 50 4 --mode parity --devices 0,6,10,12
done
for step in 8 16; do
    bash "$R/code/single_device.sh" 6 nice -n 6 python -Bu post_train.py "$ML/dry100" FullR 100 "$step" --mode dry
    python -Bu local_group.py "$ML/local2" FullR 100 "$step" --mode dry --devices 6,12
done
python -Bu local_group.py "$ML/local4" FullR 100 16 --mode dry --devices 0,6,10,12
python -B check_pilot.py "$ML" "$W" "$ML/dry.json"
```

四卡正式入口与短程验证共用程序，更换为独立目录、正式参数、实际分配的互斥设备和原始第 200 轮权重。第 200 轮 FullR 的读出须在该轮重训，文件摘要须与原始 D0-19 对应。示例仅适用于已满足这些条件的一组。

```bash
python -Bu local_group.py "$ML/formal" D0 200 4006 --mode formal --devices 0,4,6,12
```

精确恢复只在相同配置、代码、冻结权重、训练顺序及优化器状态下进行。修改方法时另建试验目录。

## 单轨与固定请求复核

保持上述导入路径和第 50、100 轮存档。numerics 为第 50 轮单设备复核，dry100 为第 100 轮 FullR 单设备复核。两套模型均取步骤 0 的请求与轨迹对照上一阶段直接生成记录，另检查短程训练后的模型是否能加载。下列命令在 code 目录运行。工作目录需持有从第 50 轮和第 100 轮导出的完整训练归档。

```bash
python -Bu single_result.py generate "$ML/numerics" D0-0 D0-4
python -Bu single_result.py generate "$ML/dry100" FullR-0 FullR-16
CUDA_VISIBLE_DEVICES='' python -Bu single_result.py score "$ML/numerics" D0-0 D0-4 --workers 12
CUDA_VISIBLE_DEVICES='' python -Bu single_result.py score "$ML/dry100" FullR-0 FullR-16 --workers 12
CUDA_VISIBLE_DEVICES='' python -Bu check_single.py "$ML" "$ML/eval-equivalence.json" --workers 10
python -Bu refresh_readout.py "$ML/dry100" 16 rows --rank 0 --probe
python -Bu fixed_result.py "$ML/dry100" 0 16 FullR-16
```
