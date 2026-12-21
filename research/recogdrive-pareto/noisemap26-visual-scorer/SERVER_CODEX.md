# 服务器执行单　独立视觉评分器与末层表征的对照

[问题与结论](README.md) · [缓存](pack26.py) · [网络](model26.py) · [拟合](fit26.py) · [指标](metrics26.py) · [同池诊断](panel26.py)

## 0　先复算原模型，不等新图像

冻结 D0 第 200 轮、8 类各 2 条。课题一只做离线评分，复用 23 的训练候选与真值。先导使用原 FullParts 的 6,546 帧和 2,048 步，主实验使用 Dense4096 的 32,768 帧和 4,096 步。内验证固定 1,646 帧、20 条日志，三轮换。25 用过的 18,034 行稀疏缓存不覆盖本次训练集，FEATURE_LOCAL 需要原始完整缓存或按本轮 manifest 校验的新副本。

沿用[上一轮环境](../noisemap25-decision-results/REPRODUCE.md)。G 是 Git 根，P1 是原划分，NEW 对应 fc35ede，Z 对应 2cf6a9b，OLD 是 23 的私有归档，含 FullParts、Dense4096、extra 和 recovery/rebuilt。NAV8 的 tokens.npy 与 FEATURE_LOCAL 严格对应。所有私有根用绝对路径并只读。OUT 新建在仓库及旧档之外。不要覆盖旧结果。

```bash
set -euo pipefail
umask 077
export G P1 NEW Z OLD NAV8 FEATURE_LOCAL
export P="$G/research/recogdrive-pareto"
export OUT="$(dirname "$P1")/visual-scorer26-run01"
cd "$P/noisemap26-visual-scorer"
bash run.sh check
CUDA_VISIBLE_DEVICES=0 bash run.sh panel
CUDA_VISIBLE_DEVICES=0 bash run.sh audit --tier pilot
CUDA_VISIBLE_DEVICES=0 bash run.sh audit --tier dense
```

- check 复核 25 已归档的全部汇总、26 的公开推论与 12 项 CPU 测试，不需要私有数据。依赖原仓库、Python、NumPy、PyTorch 和 Pillow。
- panel 不带 arm，复用旧权重和 256 帧双键的完整开发池，核对 25 的池、预测和分量哈希、标签及区间。dev-parent.json 的 S 应为 88.80283。先报告随机均匀选择的实测期望 random_S（应 ≤57.0957）、分项和同场景判对率、严重失误。dev.npz 只写旧开发面板的行和 token，不能传给训练。
- audit 只看内验证，产生各自的 parent.json 和 manifest.npz。按日志等权应复现 89.08834、90.88212。请先把这三个父模型结果归档。哈希、设备数值或帧身份不一致时先找原因，不应拿近似结果作配对基准。若缺原始相机，前三个结果仍可独立交付。

## 1　提取真实历史图像

LOGS 为本地可信 NAVSIM navtrain 的日志目录，第一层是 *.pkl。IMAGES 为能解析帧内相对相机路径的传感器根，VISION 为本地已审查的完整 InternVL 模型目录，须含能离线加载的模型配置、实现和 vision_model。优先复用产生原 ReCogDrive 末层特征时的视觉塔。不可只提供 LoRA 或动作头。若原塔无法单独加载，可用本地 DINOv2，或已复核的 TorchScript 视觉包装器。换塔必须全组使用同一版本，并明确此时包含编码器差异。

```bash
export LOGS IMAGES VISION
tier=pilot
bash run.sh pack "$tier" --scan --logs "$LOGS" --images "$IMAGES" --sides
CUDA_VISIBLE_DEVICES=0 bash run.sh pack "$tier" --images "$IMAGES" \
  --backend internvl --model "$VISION" --allow-local-code --batch 8
bash run.sh pack "$tier" --verify
```

- 默认前视从旧到新四个时间点，约 −1.5/−1.0/−0.5/0 秒，--sides 再加当前 CAM_L0 和 CAM_R0。若侧视不完整，去掉 --sides 并对全组使用四槽，不能跳过缺相机的场景。token 必须唯一，时间戳默认微秒。检查历史帧单调、同日志、首尾方向以及位姿单位。重复使用的图像按路径去重。相对位姿只是可学习输入，尚未做标定投影或逐像素运动补偿。
- 模型默认离线读取，--allow-local-code 仅对已审查的本地实现开启。默认把完整图像 resize 到 252×420，ImageNet 归一化，按 patch_size 剥离 CLS / register 再池化为 6×10。若本地视觉塔只支持原生正方形，提取阶段加 --square 并固定所有组的设置。DINOv2 使用 --backend dinov2，不传 --allow-local-code。JIT 使用 --backend jit，返回 BCHW。任何后备方案必须记录模型、预处理和缓存摘要。先抽检格网方向、过去四张不同原始图像、侧视次序、数值范围及相邻帧特征变化。
- 多卡将上面提取命令改为各卡相同 --world N 和不同 --rank 0 到 N−1。只运行一次 scan，所有提取进程正常退出后再 verify。不要同时执行单卡和多卡提取。每张唯一图占 60×C×2 字节。原始输入、token、行号、日志、缓存、私有路径和权重保留在服务器。
- 原混合序列默认沿用历史全长读取，不能推测填充位置。有精确掩码时，另开 OUT 对所有 fit、compare 传相同 --mask FILE.npz。包含 row、token、valid，valid 为 [N,2800] bool，真值表示实际非填充位置。仅接受源特征生成时相同分词器、模板、切图数和序列长度重建并抽检的掩码。切勿固定截取 2560 个 token 或依据隐藏值是否为零作掩码。若使用掩码，panel --arm 还需开发集对应的 --mask。

## 2　用相同候选验证输入贡献

五个基础实验都使用相同的独立评分器、同样多的视觉槽、同样的自车状态、相对位姿与时刻编码。网络重训，所有对照均屏蔽父模型分数与显式意图。公开默认不含逐时刻事件标签。每臂单卡单进程，示例可串行运行。多卡时各臂给不同设备即可。

```bash
fit_group() {
    local tier="$1" seed="$2" arm
    for arm in state vlm current history visual sides; do
        CUDA_VISIBLE_DEVICES=0 bash run.sh fit --tier "$tier" --seed "$seed" --arm "$arm" \
            > "$OUT/$tier/$arm-$seed.log" 2>&1
    done
}
fit_group pilot 19
CUDA_VISIBLE_DEVICES=0 bash run.sh compare --tier pilot --seed 19 --with-sides
```

四槽缓存请把循环中的 sides 与所有 compare 的 --with-sides 一并去掉。断点续训只对完整 last.pt 使用同一条 fit 命令附加 --resume。比较只读各自最佳 S 的权重，平手选早，回退原模型也必须披露新模型原分。

| 臂 | 原 VLM 末层 | 独立视觉分支 | 主要对照 |
|---|---|---|---|
| state | 遮蔽 | 遮蔽 | 轨迹、自车和导航信息有多强 |
| vlm | 有 | 遮蔽 | 末层增量 |
| current | 有 | 当前前视图重复填满各槽 | 同帧双路增量 |
| history | 有 | 过去三帧加当前前视，侧槽用当前前视填充 | **相对 current 为主比较** |
| visual | 遮蔽 | 同 history | 与 history 比较末层互补性 |
| sides | 有 | 四帧前视加当前左右前视 | 侧视增量 |

先导检验代码与信号。若 history 对 current 的 S 和 pair_TTC_gate 均无正向变化，同时 sides 相对 history 的 S 和 pair_DAC_nc 也均无改善，先检查真实图像、重复输入、标定、缓存有效性和训练收敛。若本轮各新臂都不如 state，先做训练小样本过拟合和输入扰动测试。单种子没有收益还不足以证明新增观察无用。记录是否扩量、理由和未运行的臂。允许为确认负结果按相同预设补足主实验。若扩量，跑齐可用臂和种子，避免只挑赢家。

```bash
tier=dense
bash run.sh pack "$tier" --scan --logs "$LOGS" --images "$IMAGES" --sides
CUDA_VISIBLE_DEVICES=0 bash run.sh pack "$tier" --images "$IMAGES" \
  --backend internvl --model "$VISION" --allow-local-code --batch 8
bash run.sh pack "$tier" --verify
for seed in 19 37 71; do fit_group dense "$seed"; done
CUDA_VISIBLE_DEVICES=0 bash run.sh compare --tier dense --all-seeds --with-sides
```

## 3　判读与停止条件

读 pilot/inner-19.json 和 dense/inner-all.json。输入归因看新网络内部差值。主比较为 history−current 的单赢家 S。实际替换资格另看 history−Dense4096。每次报告 S、F、W、WS、W90、new_collapse、严重组净收益、给回的分数、偏差与判对率。内验证参与选点，只作筛查。不要用多个输入组的最好结果覆盖主对照。

- 高分竞争。pair_parent80 在父 Q 双方都 ≥80 且真实分差 ≥30 的候选对上测判对率，所有臂使用相同父模型和相同候选对。pair_polar 比较 ≥90 和 <60 的轨迹。pair_same / pair_cross 按同请求与跨请求区分大分差。前者若接近随机，先解决基础判别。
- 分项。pair_TTC_gate 限双方 NC、DAC 完全通过的不同 TTC 对，pair_DAC_nc 限双方 NC 通过的不同 DAC 对。pair_EP 限双方 NC、DAC、TTC 均通过且进度相差至少 0.10。比较相应预测头而非综合分。每个有支持的池内候选对等权，平手 0.5，先平均轮换和种子，再按日志等权求分子与支持度之比，报告每项 _support。缺支持为 null，支持过少区间为空。deltas 中 _support 是共同分母。
- 若风险判对改善但 S 下降，检查极值选择偏差与公式组合，另做固定表征的联合 S 头。若真历史对风险没有价值，先确认原始视觉线索是否可见，再做轨迹投影、对齐或逐时间标签。若 visual 持平或胜过 history，暂缓额外的多层 KV 与语言 LoRA。若 vlm 胜过 state 而 history 没胜 visual，说明多模态末层在已有真实图像后的增量尚不明确。
- 只有主臂相对父模型的内验证 S 均值增加、至少两个种子增加、严重组改善并且新增严重错选没有抵消收益时，才把它作为替换候选。先锁定候选和检查点哈希，再进入原开发池。其他组如需确认仅作探索性复验。继续沿用原 D0 保护条件，最终现场 F、W、WS 配对差下界分别不低于 −1、−1、−0.5。内验证和同池重排都无法替代现场确认。

## 4　条件性开发面板

仅当上述内验证通过，使用 dev.npz 单独提取开发输入，同一塔、图像变换和视角设置。禁止用此面板选训练超参。

```bash
bash run.sh pack dev --scan --logs "$LOGS" --images "$IMAGES" --sides
CUDA_VISIBLE_DEVICES=0 bash run.sh pack dev --images "$IMAGES" \
  --backend internvl --model "$VISION" --allow-local-code --batch 8
bash run.sh pack dev --verify
for arm in current history; do
    CUDA_VISIBLE_DEVICES=0 bash run.sh panel --arm "$arm"
done
```

开发池先验证父模型和全部哈希，读取真实候选后固定新分数，再按旧标签评估。三种子在每个场景键上分别做选择，汇总各自实得，不能集成挑选。本版没有接现场实时视觉路径或新增模拟器回放。若主结论成立，下一步再独立接入现场生成与回放，并在未参与选择的日志确认。旧面板的 93 仅作研究目标。

请在同分支新增 noisemap26-visual-results，提交脱敏的两档 parent.json、dev-parent.json、各次 fit.json、inner 汇总、实际完成的开发池汇总、失败记录、相机时序与特征来源审计、训练时间和显存。各次实验标明数据和代码版本。不要提交原图、日志、逐帧数据、模型或私有路径。
