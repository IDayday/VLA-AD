"""Release official HUGSIM scores and write a comparison after the full coverage gate."""

from pathlib import Path

from spatial_vlm_hug_release import release
from spatial_vlm_hug_queue import OUTPUT
from zero_hug_protocol import TASK, read


def table(name, values):
    estimate = values["strict_minus_tracked"]["hdscore"]
    lo, hi = values["paired_reconstruction_ci95"]["hdscore"]
    base = values["mean"]["tracked"]["hdscore"]
    strict = values["mean"]["tracked-strict-history"]["hdscore"]
    return (f"| {name} | {values['pairs']:,} | {values['reconstructions']} | "
            f"{base:.5f} | {strict:.5f} | {estimate:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")


def report():
    release(OUTPUT)
    result = read(OUTPUT / "RELEASE.json")
    evidence = read(OUTPUT / "COVERAGE.json")
    text = [
        "# HUGSIM 前视空间策略全量闭环",
        "",
        "85,813 行 NAVSIM TRAIN 训练的空间 tracked 三种子集成直接运行于 HUGSIM。固定严格惯性 "
        "β=0.005，只使用本回合四帧观测，两臂每次共享同一套 K64 排序输入规则。",
        "",
        f"正式验收覆盖 {evidence['pairs']:,} 个场景与噪声配对、{evidence['episodes']:,} 个完整回合。"
        f"严格臂有 {evidence['strict_reference_frames']:,} 步使用合法上一观测重建。",
        "",
        "| 数据域 | 配对 | 重建簇 | 空间 tracked | 加固定严格惯性 | 惯性 − tracked | 配对 95% 区间 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        table("全量", result["all"]),
        *(table(region, row) for region, row in result["per_dataset"].items()),
        "",
        "表中使用原生 HD-score，区间对 81 个发布重建配置簇作配对重采样。两种政策未使用 HUGSIM "
        "结果选模，五个原噪声编号保留为确定性策略的重复回合。控制器为同一 corrected_heading_v1 原生 iLQR。",
        "",
        "[正式全覆盖收据](../../cache/hug-spatial/full-v2/COVERAGE.json) · "
        "[原生指标及按噪声层汇总](../../cache/hug-spatial/full-v2/RELEASE.json) · "
        "[封板与机械验证协议](../../notes/spatial_vlm_hug.md)",
        "",
    ]
    dst = TASK / "evidence/hug-spatial/REPORT-v2.md"
    pending = dst.with_name(f".{dst.name}.pending")
    pending.write_text("\n".join(text))
    pending.replace(dst)


if __name__ == "__main__":
    report()
