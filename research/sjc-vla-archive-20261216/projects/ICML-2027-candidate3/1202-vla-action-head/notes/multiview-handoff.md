# ReCogDrive 三相机前缀

新表示标识为 **recogdrive2b-pre1536-lfr-grid8-v1**。权重、系统提示、四个位姿和导航指令沿用冻结的单前视 ReCogDrive。输入是同一当前帧的 CAM_L0、CAM_F0、CAM_R0，按左、前、右顺序分别进入独立的 InternVL 图像占位符。每路固定 2×1 tiles 加缩略图，总共 9 tiles、2,304 个图像 token，左填充到 2,800。加入相机角色及图像分隔符后缩短了输出格式说明，保留历史位姿和原导航指令。该改动只存在三视角模块。

空间输出固定 8 行，每行左 2、中 4、右 2 列，三块分别从各自相机的两个原生空间 tiles 池化。全图均值包含 9 个 tiles，文本均值和末 token 沿用原定义。结果为 67×1536 FP16，aux 为 24×FP32。NAVHARD 合成场景从官方 source_metadata 的当前 token 恢复三路路径并核对过去四帧 token。特征模型仅接收三张当前图像和原状态。监督标签沿用原格式，只在 TRAIN 与 TUNE 单独存放。

DSW 抽查 TRAIN、TUNE、TEST、NAVHARD 原始和合成各一条。五条的单视与三视都用了 9 tiles。三视固定预处理与原生 InternVL 实现产生的像素张量逐元素相同。通过原生 chat 多图展开、视觉前向和 embedding 插入，分词及 2,800×1536 最终隐藏状态均逐元素相同。未填充长度为 2,778–2,782，aux 与单前视一致。热样本三图读取及前向用时约 0.46–0.50 s，峰值显存 4.84 GB。 [DSW 原生对照](../evidence/multiview/dsw-smoke-independent.json)

四划分共 121,346 个相机三元组，零缺失。TRAIN 85,813，TUNE 17,475，TEST 12,146，NAVHARD 5,912，包含 5,462 个合成场景。另用真实 4 条 TRAIN、2 条 NAVHARD 验证持久化分块、原加载器、原 token 与 aux，以及 TRAIN 原监督标签的一致性。单视代码的 SHA 与原缓存记录一致。 [覆盖](../evidence/multiview/input-coverage.json) · [分块验收](../evidence/multiview/verified-cache-fixture.json)

## 路径和命令

- 原图清单位于 `cache/multiview-manifests`，按原始 token 顺序并绑定原输入清单 SHA256。
- 特征输出使用原 INDEX 和分块布局，记录独立 representation、三路相机 SHA256 及管线代码哈希。可用既有 VLMFeatureStore 或 corpus 入口。
- 下面两条在任务包根目录执行。正式 16 卡入口从 CUDA_VISIBLE_DEVICES 读取已分配设备，默认每卡两进程，可通过 MULTIVIEW_PROCESSES_PER_DEVICE 配置。只写新目录。

```bash
bash src/multiview_extract_16.sh cache/multiview-features TRAIN TUNE TEST NAVHARD

for split in TRAIN TUNE TEST NAVHARD; do
  python -B src/multiview_corpus.py \
    --features "cache/multiview-features/$split" \
    --base "cache/corpus-v1/$split" \
    --out "cache/multiview-corpus/$split"
done
```

复用入口对每条样本核对 token、log、aux 和适用的训练目标，再生成新 prefix.npy。tokens、logs、aux、labels 及已有稠密评分标签由原 corpus 只读链接。输入端若需要重新核查全部三路路径，运行 python -B src/multiview_inputs.py。当前任务只执行本机小规模前向及路径核验，正式 GPU 提取由队列负责人启动。
