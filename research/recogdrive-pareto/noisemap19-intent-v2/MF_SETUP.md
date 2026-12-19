# P2 独立入口　用公开 ManeuverFlow-TF 导出八类候选

直接复用 [官方仓库](https://github.com/wyh-autonomy/maneuverflow/tree/738ac91138bf033e0a7de312310fd1f1d946478b) 的 TF 检查点。模型已经带八类 M-GMP、路由器和分意图专家。课题一的标签、权重及 ReCogDrive 特征均不参与生成。这里先研究冻结模型下同等预算的候选搜索。模型本身用过 NavTrain，这些结果仅作研发诊断。

## 1　准备受控环境

已核对上游 [检查点说明](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/checkpoints/README.md)、Git LFS 指针和 [安装步骤](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/docs/install.md)。仓库标注软件 Apache-2.0。数据和地图适用各自条款。仅本机读取官方权重，勿把第三方权重、原始场景、token 或候选推到研究分支。

在含 mf_export.py 的目录启动 Bash。WORK 为新的仓库外可写工作目录，OPENSCENE_DATA_ROOT 指向已有完整原始数据。上游与 VLA-AD 都使用名为 navsim 的包，必须分进程和环境。若服务器已有官方环境，可跳过创建。官方环境为 Python 3.9、PyTorch 2.4.1。

~~~bash
set -euo pipefail
umask 077
: "${WORK:?}" "${OPENSCENE_DATA_ROOT:?}"
export CODE="$(pwd)" MF="$WORK/maneuverflow-tf"
export REV=738ac91138bf033e0a7de312310fd1f1d946478b
mkdir -p "$WORK"
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/wyh-autonomy/maneuverflow.git "$MF"
cd "$MF"
git lfs install --local
GIT_LFS_SKIP_SMUDGE=1 git checkout --detach "$REV"
git lfs pull --include="checkpoints/maneuverflow_tf_0.906.pt"
echo '0d780bdf95253e08ad2a0048bcdfe984108f048a60961f9c1cc21dca1844becc  checkpoints/maneuverflow_tf_0.906.pt' | sha256sum -c -
conda env create -n mf-p2 -f environment.yml
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mf-p2
export PYTHONPATH="$MF" NAVSIM_DEVKIT_ROOT="$MF" NAVSIM_EXP_ROOT="$WORK/mf-exp"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps" NUPLAN_MAP_VERSION=nuplan-maps-v1.0
mkdir -p "$NAVSIM_EXP_ROOT"
python -m pip install -e .
python -B "$CODE/mf_export.py" --self-test
python -B "$CODE/mf_export.py" --check-only --repo "$MF"
~~~

检查点应为 643,879,555 字节。仅有 134 字节的文件是 LFS 指针。若下载失败，重新核对 Git LFS 可用性及网络，禁止绕过哈希检查。当前编写环境已核对公开版本与指针并运行无模型自测，未取得实际 LFS 大文件或执行 GPU 前向。

## 2　生成私有候选

[数据布局](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/docs/data.md) 要求 navsim_logs/trainval 和 sensor_blobs/trainval。只有历史 VLM 缓存不足以喂入 TF。将要比较的 NavTrain 场景写入 TOKENS 绝对路径所指的纯文本，每行一个 16 位小写十六进制 token，去重且全部属于上游 navtrain.yaml。由上层脚本按来源日志预先指定同一批 token。不要按生成结果筛选。以下操作延续上一步环境。

~~~bash
: "${TOKENS:?}"
head -n 2 "$TOKENS" > "$WORK/mf-smoke-ids.txt"
python -B "$CODE/mf_export.py" --repo "$MF" --tokens "$WORK/mf-smoke-ids.txt" \
  --out "$WORK/mf-smoke" --seed 19 --repeats 16
for seed in 239 91 137; do
  python -B "$CODE/mf_export.py" --repo "$MF" --tokens "$TOKENS" \
    --out "$WORK/mf-$seed" --seed "$seed" --repeats 16
done
~~~

输出目录必须全新。manifest.json 仅在全部请求成功后写入。多卡时用进程级切分，分配不同的输入清单和输出目录。每个进程持有一个模型，禁止在同一进程内并发注入采样噪声。单场景的基础高斯由 token 和 seed 确定，场景顺序及分片数量不改变它。

## 3　接口和验证

每个文件名为 token 加 .npz，使用 numpy.load 并设置 allow_pickle=False。token 和 seed 是标量，revision 是固定上游版本。pi[8] 是取 Top-3 之前的路由概率。noise[8,R,8,3] 是位移两维和航向一维的标准高斯。p[8,R,8,3] 是当前自车系八步绝对计划，时间间隔 0.5 秒，单位为米、米、弧度。第一维顺序为停车慢行、巡航、加速、减速、左变道代理、左转、右变道代理、右转。它表示请求的源和专家，实际运动类别须由下游独立跟踪重判。

- 沿用官方 [Agent](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/navsim/agents/maneuverflow/agent.py) 的前视三相机、LiDAR、导航与车况特征，仅读取标准 AgentInput。不得将未来轨迹、评价或其他模型的输出作为条件。
- 按官方 [生成器](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/navsim/agents/maneuverflow/model.py) 先计算一次上下文，再将显式独立的标准高斯注入 M-GMP，指定同类专家。M³F 从 t=1 到 r=0 一步求解，再解码为物理轨迹。每批至多 64 条。R=16 时每场景两批共 128 条，未改变上游部署契约。
- 首帧单独运行官方全模型取原生 64 条源，重算并对照 generated_base_hypotheses。另查自定义池第一条与独立单条前向的一致性。两项误差写入 manifest，不合格立即报错。自定义导出停在 Metric Prism 打分和 ECFR 精修前。官方最终得分不能用来表示此处基础候选的性能。
- 128 条是多臂共享诊断库。单臂固定 16 槽，每类按原顺序取前缀或按事前固定的随机索引取样。选槽不能偷看后续分数。每槽失败仍计成本。按臂报告逻辑 16 槽成本、实测生成和评分总成本，若比较在线时延需另测真实 16 槽。239 作独立参照，91 和 137 检验重复性，不新增独立场景。
- 这一路可检验意图间和意图内预算分配。M³F 给定初始状态和专家后是确定性传输。不能直接套用逐步随机 DDIM 的 GRPO 对数概率。后续先冻结生成器，在真实抽样的意图或初始标准噪声上训练可计算密度的策略，独立记录行为策略和随机变量，并跟踪多步学习曲线。
