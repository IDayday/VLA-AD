# 1B 留出评测

从仓库根运行。第一行在 DSW 单独加载场景分支，第二行向已经就绪的 DSW 真服务发送相同 JPEG。客户端逐帧使用新 UUID，禁用重定向，按 2500 ms 时限校验首个 HTTP 响应和冻结契约。结果包含每张输入的标注、模型输出、分项得分和分母。通信失败会单独记录，进程返回非零。

```bash
model-backend/.venv/bin/python -B tests/e2e/quality/evaluate.py --scene-only --output /tmp/framemate-scene.json
model-backend/.venv/bin/python -B tests/e2e/quality/evaluate.py --base-url http://127.0.0.1:8000 --output /tmp/framemate-joint.json
```

## 样本和判据

在首轮模型评测前，以单张图像目视标注冻结了输入、场景、拒答原因和构图判据。每个文件的 SHA-256 与标注一并记录在 [cases.json](cases.json)。样本均来自开发团队单独准备的公开素材或自行合成的画面。服务收到的取景帧禁止留存和训练。

- **应给建议的 12 张照片。** 每类三张独立源图，各图只计一次。每张都保留视觉主体的核心矩形和可接受的主方向；例如 Kerwin 人像的额头被上边裁掉，应向上移动，蛾的翅膀被左边截断，应向左移。对于有多种合理取法的照片，标注明确列出允许的方向及理由。
- **场景正确。** 以全体应给建议的照片为分母，拒答计错。分支单测读出自身输出，HTTP 联测以实际返回的场景计分。
- **构图正确。** 主方向命中列表，建议框覆盖核心矩形至少 90%，建议框面积为上传画面的 0.20 至 2.25 倍。上述两张输入有明确的截断边，建议框须向标注边越出至少 0.02 个归一化单位。覆盖率按相交面积除以标注核心区域面积计算。联合正确要求实际 HTTP 200、通过响应校验、返回 `ok`，且场景与构图同时正确。
- **应拒答的 6 张受控图。** 接近全黑和带微弱边界的低光帧应为 `low_light`；均匀墙面和渐变墙面应为 `no_subject`；清晰的日程表和色卡有明确内容，场景属于四类之外，应为 `low_confidence`。以全部 6 张为分母，分别统计正确原因数和错误放行数，另报每种原因的分子与分母。
- **适用范围。** 这套小样本用于 B03/B04 定向诊断。几何得分反映单次目视标注的核心主体与方向，摄影师可能另有合理取景。两张故意截边的照片属于受控取景，其余照片也经过必要的画幅适配。只有通过真实手机连续取景才能评价移动后的稳定性和摄影体验。B05 如需训练，另行准备训练集；任何依据本留出集调参的新版本，应另外报告新留出集结果。

## B04 首轮基线与复测口径

标注冻结提交为 `7866158`。运行前的输入检查发现 Hopper 图带有原图注释，用无损方式删除 JPEG COM 段，核对解码后每个 RGB 像素相同，并同步这一张的字节校验和。最终 `cases.json` 的 SHA-256 为 `54a6209e25ff7ac83f2d26c29d89928436ad46417989fcc2a6eec2632045b172`。全部 18 张图均通过原始客户端的 JPEG 检查。权属核对覆盖 8 张公有领域照片、1 张 CC0 与 3 张 CC BY 2.0 照片（下表逐项列出）。

| 应给建议 | 人像 | 风光 | 夜景 | 微距 | 全部 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B03 单独场景正确 | 3/3 | 2/3 | 3/3 | 3/3 | 11/12 |
| B04 HTTP 场景与构图同时正确 | 3/3 | 1/3 | 3/3 | 2/3 | 9/12 |

18 次 HTTP 调用全部得到契约内响应。6 张应拒答图均返回正确原因，误放行 0/6。12 张应给建议图中，沙丘被判低置信，瀑布回传向上，露珠回传向右。所有 11 个已返回的框完整包含标注的核心区域。两张截边图都返回了预期的方向和越界框。

B05 的候选在相同模型服务、同一帧集和相同判据下逐项与基线配对。单列新纠正的帧、原正确现错误的帧、各场景联合得分与拒答变化；用独立入口复验真实 HTTP 恢复及往返时延。记录训练/开发来源与本表的交叉核对结果。候选及选取标准须在复测前定下；对这组已揭晓的样本做出的改进，只表示固定基准上的变化。

### B05 原作交叉核对

| 定向训练来源 | 实际文件数 | 来源清单 SHA-256 |
| --- | ---: | --- |
| [构图清单](../../../model-backend/training/composition/photos.json) | 140 | `6d2b5184107d91f8a6556848dd428735366e12972c65fe45b4e9bd58f0b8aefa` |
| [场景清单](../../../model-backend/training/scene/photos.json) | 111（训练 60、验证 51） | `927fa61976b93b865c8bec3f26f319bf2edc75be8f4b39b0ee36fcb9b36212c1` |
| [构图追加盲验](../../../model-backend/training/composition/blind.json) | 41（41 位作者） | `ea4ba26cfdd11d0c57bfe5ba58671ca34a4bda66c9d1d96ef8ccc7d0e292b0a0` |
| [场景追加盲验](../../../model-backend/training/scene/additional-validation.json) | 24（23 位作者） | `49a0d12c7bd297d7dc5fa571611ef5b3a45a6290ef23ca0771783201edfccefd` |

逐一核实四份清单中的文件 SHA-256，并以来源页面、作品名、原作编号和作者与 12 张留出照片交叉核对。各清单内部的文件摘要均唯一。两个分支的追加盲验集与各自原清单的作者、原作页面编号及文件摘要均互斥。唯一相同的发布机构为 Alabama Extension。目视核对显示，构图清单中的作品拍摄一簇白色雏菊，留出图则为黄色花朵上的蜜蜂。

对每张来源照片与全部 18 张留出帧进行 SIFT 双向比值匹配，再对有足够匹配点的图像对使用仿射 RANSAC 核验裁剪、缩放的几何一致性。预先用留出原图作阳性对照，12/12 均可匹配到其重编码、裁切后的留出版本。四份清单的原图均未检出与留出同源的作品。核对范围仅覆盖项目此次定向训练、开发和测试清单。

## 许可与处理

下列照片缩放并裁为设备支持的 4:3、3:4 或 1:1 画幅，去除元数据，以 JPEG 重新编码。ID 与 frames 目录中的文件同名。CC BY 2.0 照片沿用原作署名和许可。[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

| ID | 作品与作者 | 使用依据与来源 |
| --- | --- | --- |
| portrait-family | Migrant Mother，Dorothea Lange（FSA） | 美国联邦政府摄影。[美国国会图书馆](https://www.loc.gov/resource/fsa.8b29516/) |
| portrait-hopper | Grace Hopper，James S. Davis（美国海军） | 美国联邦政府摄影。[原作](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg) · [所用版本](https://github.com/matplotlib/matplotlib/blob/v3.10.7/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg) |
| portrait-kerwin | Joseph Kerwin portrait，NASA | 美国联邦政府摄影。[原作及许可](https://commons.wikimedia.org/wiki/File:Astronaut_Joseph_Kerwin_portrait.jpg) |
| landscape-dunes | Great Sand Dunes National Park and Preserve，M. Reed（NPS） | 美国联邦政府摄影。[原作及许可](https://commons.wikimedia.org/wiki/File:Great_Sand_Dunes_National_Park_and_Preserve_(32382686824).jpg) |
| landscape-lake | Scenic view of a mountain lake in Glacier National Park，Gentry George（USFWS） | 作者发布至公有领域。[原作及许可](https://commons.wikimedia.org/wiki/File:Scenic_view_of_a_mountain_lake_in_glacier_national_park.jpg) |
| landscape-waterfall | Lower Falls and rainbow from Red Rock Point，Jacob W. Frank（NPS） | 美国联邦政府摄影。[原作及许可](https://commons.wikimedia.org/wiki/File:Lower_Falls_and_rainbow_from_Red_Rock_Point_-_Flickr_-_YellowstoneNPS.jpg) |
| night-aurora | Northern Lights over Lake McDonald，Glacier NPS | 美国联邦政府摄影。[原作及许可](https://commons.wikimedia.org/wiki/File:Northern_Lights_over_Lake_McDonald_(16630799188).jpg) |
| night-city | City at Night，It's No Game | CC BY 2.0。[原作及许可](https://commons.wikimedia.org/wiki/File:City_at_Night_(12991192403).jpg) |
| night-tree | Joshua tree at Night，Anna Cirimele（NPS） | 美国联邦政府摄影。[原作及许可](https://commons.wikimedia.org/wiki/File:Joshua_tree_at_Night_(53433937851).jpg) |
| macro-bee | Bee (Pollinator) on Yellow Flower，Janet Guynn / Alabama Extension | CC0 1.0。[原作及许可](https://commons.wikimedia.org/wiki/File:Bee_(Pollinator)_on_Yellow_Flower.jpg) |
| macro-dew | Water droplets，Thomas Bresson | CC BY 2.0。[原作及许可](https://commons.wikimedia.org/wiki/File:Water_droplets.jpg) |
| macro-moth | Moth macro，Thomas (Thom) Quine | CC BY 2.0。[原作及许可](https://commons.wikimedia.org/wiki/File:Moth_macro_(6850152119).jpg) |

两张低光、两张空墙、日程表与色卡由本项目为该测试生成。
