"""Add the matched Qwen continuation diagnostic from the completed initial alternative."""
from build_motion_report import TASK, detail, link, para, read
from feedback_data import save_json


def run():
    base="results/qwen-hugsim-forks-rl-continuation/"
    d=read(base+"contrasts-final.json")
    a=read(base+"acceptance.json")
    assert a["completed"]==a["expected"]==16
    assert d["accepted_episodes"]==d["expected_episodes"]==32
    body=detail("起初考虑的另一条路线，短时驾驶动作的排序是否依赖后续驾驶器",
       para("在四个重建上按相同初态和前缀，用 IL 或 RL 动作头短时驾车，然后分别交给 IL 或 RL 续驾。每个重建有两个独立续驾种子。"
            "同一数值控制用于对齐分支，比较交接前的相机、自车状态和动作噪声。该项是对最初探索方向的小样本复核。")+
       para(f'两种续驾共 {d["accepted_episodes"]} 个原生回合，全部 {d["complete_scenario_seed_pairs"]} 个“重建／种子”组结果齐备。'
            f'在两边都确实进入续驾的 {d["pairs_with_both_continuations_executed"]} 组中，有 {d["reversal_count"]} 组短时动作头的 HD-Score 排序随后续驾驶器反转。'
            f'两个种子均出现相同方向反转的重建为 {len(d["same_direction_reversal_both_seeds"])} 个，来自 KITTI-360。'
            '实际 2,376 个原生执行步中，IL 续驾为 962 步，RL 续驾为 1,414 步。四个重建均在两种子下实际进入了续驾交接。'+
            link(base+"contrasts-final.json","逐重建、种子的匹配与分差")+" · "+link(base+"acceptance.json","16 个 RL 续驾原生回合")+
            " · "+link("results/qwen-hugsim-forks-replay/acceptance.json","16 个 IL 续驾原生回合")))
    save_json(TASK/"results/report-forks.json",{"section":body})


if __name__=="__main__":
    run()
