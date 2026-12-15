# DrivoR第一批已完成

状态：COMPLETE_DRIVOR_BATCH1_ACCEPTED。全部授权实验和报告完成，没有待恢复计算，不自动开展后续实验。四DLC与常驻启动器保留，两个师兄节点未查询／管理。

## 结果

TEST实际93.690572，Oracle99.329003；FULL_TRAIN实际96.517160，Oracle99.593923。实际全部64个ID都使用，TEST Top8占22.82%；均分Oracle Top8占31.45%。默认首个Oracle有严重平局偏置；唯一最佳分布更集中，详见正式报告。

## 复核入口

- PLAN.md、CLOSEOUT.json、analysis/ACCEPTANCE.json、analysis/REPORT_VALIDATION.json。
- upstream/DrivoR：origin/main f026654...官方树＋官方模型/DINOv2资产，共1556文件；manifests/OFFICIAL_COPY.json逐文件校验。
- manifests/EXISTING_ASSET_AUDIT.json：旧结果只读审计，未复制。旧pickle仅获选轨迹，训练proposal为FP16且缺64条真实PDMS，不能回答Oracle分布。
- runs/FORMAL：FP32所有64条轨迹、原生代理分／分项与实际索引；analysis/COMPONENTS.npy是真实全部64条分项，字段顺序score/NC/DAC/EP/TTC/Comfort/DDC。
- analysis/COMPLETE.json：逐ID分布、平局均分／唯一最佳、导航分层风格、独占贡献。analysis/*_MATRIX.npz：64×64对应。
- analysis/figures：标准绘图工具生成的5个独立PNG，正式HTML内嵌主要图。
- code/dr_infer_v2.py：逐场景官方生成；dr_score_v2.py／dr_score_run.py：全64条批量物理滚动、逐候选参考归一化。
- resources/EXPLAINED_FAILURES.json：原烟测失败，原结果保留；未领取旧任务在retired_queue。
- resources/FINAL_RESOURCES.json：节点现场状态、时限；没有停止／释放。

正式报告：doc/work-output/1028-drivor_batch1/drivor_candidate_distribution.html。
