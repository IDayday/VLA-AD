# Batch22 optimized SFT Stage3 preparation

- R0 scientific configs under configs/B22-OPT-SFT-{NAT,BAL}/FORMAL_V1.json. Source group points at original B22 cold inputs, public IL fresh initialization. Global64, rank4, exact NAT/BAL and original update LR course unchanged.
- Formal training has NOT started; latest authorization says finish Stage2 then Stage3. R0/R1 engineering can run while Stage2 computes.
- Model `b22_optsft_model_v1.py` explicitly preserves native scalar `(randn[1,8,3], randint[1])` RNG order. All actual train-mode dropout probabilities are zero (inspection proof).
- Numerical caps frozen BEFORE candidate/quality comparisons. DSW NAT batch1/2/4 pass normal and masked tail, RNG exact. `b22_optsft_dsw_compare_v2.py --sampling NAT --timing-only` is running in tool session5902 (three interleaved repeats,32warm+256steady).
- DSW BAL correctness/timing still required; must use v2, no timing-only until its correctness exists. V2 panel uses ensure existing identity, avoiding rerunning into V1 exclusive path collision.
- Preliminary NAT timing: original about0.37s/update; mb2 about0.18s; mb4 about0.10s. These are DSW only, NOT real16 or formal measured cost.
- `b22_optsft_train_v1.py` is prepared, unsubmitted/untested. It derives from original v15 resume/extension implementation, original sourcegroup Reader, optional native/optimized backend, preserves fixed global64 and scalar RNG draws. Need actual DSW short-update/resume and real16 throughput/numerical/tail/resume gates BEFORE formal run.
- No public facilities altered, no running original GRPO interrupted. Stage2 controller/service v2 PID252030 auto-audits its scientific completions.

- Stage2 independently COMPLETE including report: `../stage2_s0_feedback_v1/acceptance/STAGE2_DELIVERY_V2.json`, `REPORT_STAGE2_V1.json`. Formal Stage3 may proceed immediately once engineering gates pass.
- Real16 combined NAT/BAL benchmark already queued, group b22_optsft_v1, waits for both DSW throughput proof statuses. Entry `b22_optsft_real16_compare_v1.py`; submitted code closure is FROZEN. Do NOT edit it.
- NAT DSW timing done, BAL DSW numerical gates pass and timing is running via foreground sequence session89549.
- New foreground public wrapper v8 session70323 covers b22_optsft_v1. Combined event tail77917 stays active.
- Prepared formal trainer `b22_optsft_train_v1.py` (not yet submitted), DSW short/resume driver (not run while BAL DSW is busy).

## Latest user steering and live state

- User explicitly parked both original RL long courses. They are STOPPED and independently saved: NAT U8576, BAL U8384. `../resources/USER_RL_PAUSE_DELIVERY_V1.json` contains verified immutable snapshots, full16-rank RNG/optimizer/scaler/LR/cursor and resume commands. Do NOT resume automatically. Raw public tasks correctly retain FAILED/-15 because intentionally stopped, not scientific failure.
- Original B22 private admin now v14/PID402410; it skips parked GRPO routes. Stages2/3 unchanged. Nodes, public workers, idle fill retained.
- Stage2 COMPLETE, canonical report v16 marks RL held. S2 `acceptance/STAGE2_DELIVERY_V2.json` and `acceptance/REPORT_STAGE2_V2.json` are current.
- Both NAT/BAL DSW correctness and interleaved timing COMPLETE. DSW graph profiling and 8-update native/optimized/split resume all PASS. See `acceptance/TRAINING_FLOPS_CALIBRATION_V1.json`, `engineering/DSW_SHORT_UPDATES_AND_RESUME_V1.json`.
- Actual16 NAT/BAL combined numerical/tail/RNG/throughput benchmark RUNNING (node dlc1h9na4r4joe5k, started11:27UTC). Its code closure frozen. Next automatic step is actual16 short/resume gate, then two formal optimized SFT courses (fresh public IL), asynchronous full TUNE and3-role selection.
- Current private optimized admin `resources/CURRENT_ADMIN.json` points to controller_v3 and its LIVE. v3 fixes cost-only eligibility before quality reads and waits for public CPU score COMPLETE before the final sufficient frontier.
- Foreground public wait v9 session53901 covers all groups and own admin health; combined tail77917. Sessions89549/62464 DSW pipelines should be completed; close/read final outputs as needed.
- NOT DONE: actual16 benchmark/resume, formal SFT+all TUNE, S0COST/G1COST/SUFFICIENT selections and TRAIN/TEST, final costs, independent stage3 acceptance/report. Controller does not yet have final population/cost/report acceptance routines or formal5-10min scientific early checks; these still need implementation.
- Formal training code `b22_optsft_train_v1.py`, cost/model/submit helpers are now DSW tested but will become immutable when actual16 short/resume task submits. Use new versions if bugs arise thereafter.

## USER STOP OVERRIDES ALL PRIOR CONTINUATION NOTES

User subsequently ordered SFT held immediately. Controller_v6/PID617098 was stopped, and the sole running actual16 short-resume task v3 was terminated by an identity-checked remote command. `resources/SFT_STOP_ACK_V1.json` proves its task PGID exited and lists all retained completed checkpoints. There are NO running or pending `b22_optsft_` jobs. No formal optimized SFT long course has started. DO NOT restart the stage3 admin or submit further SFT without new user resume authorization. Stages2 accepted outputs, both parked original RL snapshots, all code/logs/engineering assets remain. Nodes/workers/public fill/utilization services remain enabled.
