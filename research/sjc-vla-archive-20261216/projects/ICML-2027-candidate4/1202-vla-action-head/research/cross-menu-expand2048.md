# TRAIN 跨菜单宽盒扩展到 2,048 场

原登记的继续门为真。扩展沿用同一 32 维欧氏嵌入、原物理外盒、两种动作划分、两折和 v1 PDMS / v2 单场 noEC 分。使用原研究的 1,024 个完整场景对。首 128 对的 256 场复用已签的原始证书，其余 896 对的 1,792 场按原抽样顺序追加。不重新划分动作、调阈值或改求解规则。宽盒结论的对象是另一菜单中哪条命令可能成为最近动作。盒内连续点可以不符合动力学。 [原合同](cross-menu-contract.md) · [正式扩展清单](../runtime/cross-menu-expand2048/PLAN.json)

**揭分边界。** 在这次扩展登记以前，项目已经揭示过全 2,048 场的有限中心结果及首 256 场的宽盒结果。因此项目已经见过对应的 D 标签。新登记固定本次宽盒算法、场景范围及输入限制。每个盲态进程只打开所属条件、折和版本的原 E-only 文件。D 在同一进程只以 32 个动作 ID 和几何坐标出现。两折的 E 和 D 角色会互换，由不同进程处理。原始标签矩阵和既有逐场成绩由盲进程文件打开检查拦截。全 2,048 场的八套兼容集合完成独立校验并封存后，另一个进程才在本次扩展中读取原生 D 分数。

新场景直接调用原 cross_menu_solve.solve_one。所有证明的独立复核直接调用原 cross_menu_audit.replay，核查盒内见证、边界并列、全组合排除与数值未决。旧 256 场的八个压缩原始分片依原 SHA 读取，各行重放结果必须与原已签 verifier 输出严格相等。旧行 LP 重跑数为 0。封存阶段核验四份批回执、24 个块、每块八个条件与全部原始/独立回放 SHA，对照固定场景对与 D 原序，拒绝缺行、重复、额外证书及未决候选被移除的情况。空下界、空上界、常量 E 或 D 都保留在分母中。

## 执行与成本

正式清单与工程源码已封存。下列四批各包含 448 个新场景及 64 个旧场景的证书复算，每批使用 32 CPU、0 GPU，建议 48–64 GiB 内存，根据节点排队设置 25 分钟超时。每批四个新块的八个证书进程并行。盲求解和复核使用不同子进程。单个子进程写到临时目录并以原子重命名提交，批次重试先核对已完成回执和校验和。

~~~bash
cd /mnt/workspace/ICML-2027-candidate4/1202-vla-action-head
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=runtime/cross-menu-expand2048
i=0  # 独立 CPU job 分别替换成 0 至 3
python -B src/node.py run python -B src/cross_menu_expand.py batch \
  --root "$p" --batch "$i" --workers 32
~~~

以下两个进程只在四个正式批次完成后运行。它们可以在同一个 CPU 作业中顺序执行。

~~~bash
p=runtime/cross-menu-expand2048
python -B src/cross_menu_expand.py seal --root "$p"
python -B src/cross_menu_expand.py reveal --root "$p"
~~~

封存写 SEALED.json，揭分授权写 D-label-reveal-authorized.json，最终汇总位于 revealed/summary.json。分别报告 all_2048 和 new_1792_excluding_prior_256。两者均保留八个原始条件和按协议/动作划分合并两折的四个视图，报告原生 0–1 后悔、同尺寸随机校准、存在及全近优比例、已证集合与包含未决的上界集、空集合分母及条件后悔区间。按源录制重采样 2,000 次；同一录制的两折一起重采样。该补充面板去掉触发继续门的原 256 场，仍复用同一 TRAIN 录制与原冻结数据源。

旧 256 场在 32 CPU 上从第一分片布局写出到完整封存约 78.9 秒，合计 200,685 次 LP 和 24.7 MB 证书。按频率线性估计新增 1,792 场约 140 万次 LP、173 MB 原始压缩证书。不同场景的合格站点组合数会改变负载，给各批 5–15 分钟估算，正式耗时以后以日志为准。保守给盲证书、复核、临时文件和最终逐场输出共 2 GiB 项目盘空间。

## DSW 验收

DSW 只求解第一对新增 TRAIN 场景，八套条件均独立重放，1,024 个 D 分类用了 1,370 次原 LP。工程封存仅生成 SMOKE-SEALED.json，揭分入口对它拒绝访问标签。额外的合成用例覆盖空兼容集、数值未决留在上界、缺少未决候选时拒收、全常量 E 的统计分母。正式计划与工程回执分别绑定原 E-only 账本、原 256 证明、源文件和参数锁。 [工程验收回执](../records/cross-menu-expand-engineering.json) · [执行代码](../src/cross_menu_expand.py)
