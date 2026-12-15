"""Train and score all four epochs in order on the authorized public worker."""

import json
import math
from pathlib import Path
import socket
import subprocess
import time

from evaluate import evaluate
from verify_frozen import verify


TASK = Path(__file__).resolve().parents[1]
NODE = "dlc1eyurd7t0qa1g-master-0"
TRAIN = TASK / "runs/train"
RECORDS = TASK / "records"
STEPS_PER_EPOCH = 1317
EPOCHS = 4
BASELINE = (87.06229061164179, 86.82088801309935)


def read(path):
    return json.loads(path.read_text())


def publish(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def training_complete(checkpoint, epoch):
    needed = ("model.safetensors", "config.json", "tokenizer.json", "optimizer.pt",
              "scheduler.pt", "trainer_state.json", *(f"rng_state_{i}.pth" for i in range(16)))
    if not all((checkpoint / file).is_file() and (checkpoint / file).stat().st_size for file in needed):
        return False
    state = read(checkpoint / "trainer_state.json")
    return (state["global_step"] == epoch * STEPS_PER_EPOCH
            and state["max_steps"] == EPOCHS * STEPS_PER_EPOCH
            and math.isclose(state["epoch"], epoch, abs_tol=1e-6))


def train_epoch(epoch, previous):
    dest = TRAIN / f"checkpoint-{epoch * STEPS_PER_EPOCH}"
    if training_complete(dest, epoch):
        return dest
    if dest.exists():
        dest.rename(dest.with_name(f"{dest.name}.incomplete-{time.time_ns()}"))
    cmd = ["bash", str(TASK / "code/train.sh"), "formal", f"callbacks.audit.stop_after_epoch={epoch}"]
    if previous is not None:
        cmd.append(f"trainer.resume_from_checkpoint={previous}")
    log = RECORDS / f"train-epoch-{epoch:02}.log"
    with log.open("ab") as output, subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT) as process:
        while True:
            try:
                result = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print(f"epoch {epoch}: training, last progress {TRAIN / 'progress.json'}", flush=True)
    if result or not training_complete(dest, epoch):
        raise RuntimeError(f"Epoch {epoch} did not produce a complete checkpoint: {log}")
    return dest


def report(rows):
    directory = TASK.parent / "doc/work-output" / TASK.name
    directory.mkdir(parents=True, exist_ok=True)
    data = []
    for row in rows:
        cells = "".join(f"<td>{x}</td>" for x in (
            row["epoch"], f'{row["step"]:,}', f'{row["pdms"]:.4f}', f'{row["epdms"]:.4f}',
            f'{row["pdms"] - BASELINE[0]:+.4f}', f'{row["epdms"] - BASELINE[1]:+.4f}',
            f'{row["coverage"]:,}', f'{row["eval_seconds"] / 60:.1f}',
        ))
        data.append(f"<tr>{cells}</tr>")
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>2 Edge 冻结视觉分支的 NAVSIM 联合训练</title><style>
    :root {{color-scheme:light;--paper:#f6f8fc;--ink:#16263b;--mute:#50647c;--blue:#0c5990;--line:#d6e0ed}} body {{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 system-ui,sans-serif}} main {{max-width:980px;margin:3rem auto;padding:0 1.6rem 4rem 12rem}} aside {{position:fixed;left:2rem;top:4rem}} aside a {{display:block;margin:.65rem 0}} a {{color:var(--blue)}} h1 {{font-size:2.2em;line-height:1.2;margin:.4rem 0 1rem}} h2 {{margin-top:2.5rem}} p {{max-width:76ch}} .state {{color:var(--blue);font-weight:650}} .table {{overflow:auto;border:1px solid var(--line);border-radius:.8rem;background:white}} table {{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}} th, td {{padding:.7rem .9rem;text-align:center;border-bottom:1px solid var(--line)}} th {{background:#eaf2fb}} tr:last-child td {{border-bottom:0}} @media(max-width:800px) {{aside {{position:static;margin:1rem 1.2rem}} aside a {{display:inline;margin-right:1rem}} main {{margin:1.5rem 0;padding:0 1.2rem 3rem}}}}
    </style></head><body><aside aria-label="目录"><a href="#results">逐轮分数</a><a href="#protocol">实验协议</a><a href="#evidence">复核材料</a></aside><main><h1>2 Edge 冻结视觉分支的 NAVSIM 联合训练</h1><p class="state">已通过全量 NAVTEST 验收 {len(rows)} / 4 轮</p>
    <h2 id="results">逐轮分数</h2><p>PDMS 与单阶段 ePDMS 都以 0–100 分衡量预测轨迹的安全性、合规性与行驶质量。差值以第 4 批 g2 第 4 轮主种子的 87.0623 / 86.8209 为参照。</p>
    <div class="table"><table><thead><tr><th>Epoch</th><th>优化步</th><th>PDMS</th><th>单阶段 ePDMS</th><th>Δ PDMS</th><th>Δ ePDMS</th><th>场景数</th><th>评测分钟</th></tr></thead><tbody>{''.join(data)}</tbody></table></div>
    <h2 id="protocol">实验协议</h2><p>只训练语言模型、输出头和动作专家。ViT 和视觉投影层逐张量核对冻结。动作专家条件 KV 已切断梯度，沿用全局梯度裁剪。使用原始 2 Edge 起点、第 4 批 g2 的相机与训练清单。四轮均独立评估 12,146 个 NAVTEST 场景，随机种子 20261121，两个评分器使用同一条轨迹。第 4 批按分段延长学习率调度，本次按固定四轮安排，分数差值包含这一配置差别。</p>
    <h2 id="evidence">复核材料</h2><ul><li><a href="../../../{TASK.name}/PLAN.md">实验计划</a></li><li><a href="../../../{TASK.name}/records/results.json">逐轮分数及回执位置</a></li><li><a href="../../../{TASK.name}/records/dsw-accepted.json">DSW 单卡验收</a></li><li><a href="../../../{TASK.name}/records/queue.json">公共计算池提交回执</a></li><li><a href="../1127-batch4-edge-navsim-posttraining/report.html#main">第 4 批正式报告</a></li></ul></main></body></html>"""
    temp = directory / "report.tmp"
    temp.write_text(html)
    temp.replace(directory / "report.html")


def update_navigation():
    nav = TASK.parent / "doc/研究导航.md"
    if f"../{TASK.name}/PLAN.md" in nav.read_text():
        return
    with nav.open("a") as stream:
        stream.write(f"| [2 Edge 冻结视觉分支的联合训练](../{TASK.name}/PLAN.md) | 冻结 ViT 和视觉投影层，联合训练 LLM 与动作专家。完成四轮 NAVTEST 的 PDMS 和单阶段 ePDMS。 | [正式报告](work-output/{TASK.name}/report.html) |\n")


def main():
    if socket.gethostname() != NODE:
        raise RuntimeError(f"The task must run on {NODE}")
    if read(RECORDS / "dsw-accepted.json")["status"] != "PASS":
        raise RuntimeError("DSW acceptance is required")
    rows = []
    previous = None
    for epoch in range(1, EPOCHS + 1):
        publish(RECORDS / "live.json", dict(status="TRAIN", epoch=epoch))
        checkpoint = train_epoch(epoch, previous)
        audit = read(TRAIN / f"training-audit-{epoch:02}.json")
        if audit.get("status") != "PASS" or audit["world_size"] != 16 or len(audit["changed"]) != 3:
            raise RuntimeError(f"Missing formal parameter update audit for epoch {epoch}")
        frozen = verify(TASK.parent / "public/models/Alpamayo2-Edge", checkpoint)
        publish(RECORDS / f"frozen-epoch-{epoch:02}.json", frozen)
        publish(RECORDS / "live.json", dict(status="NAVTEST", epoch=epoch))
        output = TASK / "runs/navtest" / f"epoch-{epoch:02}"
        scores = evaluate(checkpoint, epoch, output)
        for version, name in (("v1", "PDMS"), ("v2", "ePDMS")):
            metric = scores[version]
            if metric["metric"] != name or metric["coverage"] != 12146 or metric["seed"] != 20261121:
                raise RuntimeError(f"Invalid NAVTEST receipt for epoch {epoch}: {metric}")
        row = dict(epoch=epoch, step=epoch * STEPS_PER_EPOCH, checkpoint=str(checkpoint), coverage=12146,
                   seed=20261121, pdms=scores["v1"]["value"], epdms=scores["v2"]["value"],
                   eval_seconds=scores["seconds"], acceptance=str(output / "accepted.json"))
        rows.append(row)
        publish(RECORDS / "results.json", rows)
        report(rows)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        previous = checkpoint
    update_navigation()
    publish(RECORDS / "live.json", dict(status="PASS", completed_epochs=EPOCHS))


if __name__ == "__main__":
    main()
