# 复核软标签和同容量正式对照

在每个源场景用冻结 World4Scorer 对完整 64 槽评分。六个 logits 分别取 sigmoid，按作者接口顺序记为碰撞 NC、可行驶区域 DA、方向 DD、碰撞时间 TTC、前进 EP、舒适 C。训练时输入评分器的是一个完整动作集合，软分依赖其他槽。原生仿真回报则是执行同场景中那一条命令产生的实际结果。

两个用于蒸馏的标量为

$$
q_1 = p_{NC}\,p_{DA}\,(5p_{TTC}+5p_{EP}+2p_C)/12,
$$

$$
q_2 = p_{NC}^{10}p_{DA}^{13}p_{DD}^{6}\,(14p_{TTC}+15p_{EP}+2.1p_C)/31.1.
$$

第二个数是作者的 v2 训练读出，完整 NAVTEST ePDMS 在正式计分前还按相邻提交轨迹计算跨帧舒适度。候选生成阶段的两个教师赢家用作者原设备、原精度的对数域程序确定，以保留近并列间的原决策。可执行学生的两项预测概率取算术平均并选最大槽，下发一条四秒轨迹供两套原生评价器分别执行。

[软值计算](../src/edge_proposals/data.py) · [作者读出的近并列核验](edge-world-selection-correction.md) · [PPU 上的原生选轨绑定](../runtime/edge-proposal-transfer/full/labels/complete.json) · [全部原始、同容量和动作对齐策略的正式三指标明细](../delivery/edge-g2-actual-action/matched-execution.csv)

未更新的评分头、以教师轨迹原生分重训、以学生轨迹原生分重训三种条件有完全相同的全 A 生成器。后两者在5,120个源场景各保留50%的原有教师软分，优化器、初始状态及训练曝光相同。前者没有额外的重训步骤。为解释 NavHard 两个混合读出共同下降的原因，另增加只有软教师监督、只有学生轨迹原生监督的既有打分头在 NavHard 的逐组验证。这是首轮评审后加入的对照，保留全部两种子；结果与同稿审稿的原有数字分开报告。

已完成的纯软分追补给出93.278 PDMS、91.188完整 ePDMS、41.587双阶段 NavHard。主混合相对纯软分分别为+0.364、+0.098和−2.935，完整单阶段ePDMS差的44录制区间下界为−0.00023。[单阶段同量软分对照](../runtime/edge-full-support/navtest-refit-followup-v1/complete.json) · [双阶段同量软分对照](../runtime/edge-full-support/navhard-refit-followup-v1/complete.json)
