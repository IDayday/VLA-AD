"""Build the first-batch TRACE report from accepted full evaluations."""

import csv
import json
import statistics
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
OUTPUT = TASK / 'output'
ALPA_RUN = OUTPUT / 'privileged875'
ALPA = ALPA_RUN / 'scored'
NAV = OUTPUT / 'navsafe/dlc-native-full280'
EDGE = OUTPUT / 'navsafe-edge/dlc-full280'
DOCUMENT = TASK.parent / 'doc/work-output' / TASK.name / 'report.html'
BASE = f'../../../{TASK.name}'
EVAL875 = Path('/mnt/data/alpasim/0.197.0-ppu22/public/manifests/nurec-26.01-eval875.csv')
VAL441 = Path('/mnt/workspace/Alpamayo/public/alpasim/data/scenes/scene_suites/curated_val.csv')


def read(path):
    return json.loads(path.read_text())


def map_inventory():
    info = {}
    for directory in (ALPA_RUN / 'formal', *sorted(ALPA_RUN.glob('retry-*'))):
        for log in sorted(directory.glob('rank-*/driver.log')):
            for line in log.read_text().splitlines():
                if line.startswith('{"clip":') and 'lanes_with_speed_limit' in line:
                    row = json.loads(line)
                    clip = row['clip']
                    if clip in info and info[clip] != row:
                        raise ValueError(f'Inconsistent map information for {clip}')
                    info[clip] = row
    if len(info) != 875:
        raise ValueError(f'Missing map receipts, found {len(info)}/875')
    (ALPA / 'map-inventory.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    return (sum(bool(row['lanes_with_speed_limit']) for row in info.values()),
            sum(bool(row['static_controls']) for row in info.values()))


def metric_table_rows(metrics):
    return '\n'.join(
        f'<tr><th scope="row">{name}</th><td>{row["Scene Score (0-1)"]:.4f}</td>'
        f'<td>{row["At-fault Incident Distance (km)"]:.3f}</td>'
        f'<td>{row["failure_counts"].get("left_corridor_laterally", 0)}</td>'
        f'<td>{row["failure_counts"].get("offroad", 0)}</td>'
        f'<td>{row["failure_counts"].get("collision_at_fault", 0)}</td></tr>'
        for name, row in metrics.items())


def nav_row(name, row):
    return (f'<tr><th scope="row">{name}</th><td>{row["scored"]}／{row["cells"]}</td>'
            f'<td>{row["driving_score_mean"]:.2f}</td><td>{row["success_rate"]:.2%}</td>'
            f'<td>{row["efficiency_pct_mean"]:.2f}</td><td>{row["comfort_mean"]:.2%}</td></tr>')


def edge_section():
    path = EDGE / 'ACCEPTANCE.json'
    if not path.exists():
        return '', ''
    report = read(path)
    if (report['status'], report['scope'], report['planned'], report['model']) != (
            'SCORED', 'full_test', 280, 'alpamayo2_edge'):
        raise ValueError('Missing complete NavSafe Edge acceptance')
    query = report['edge_inference']
    overall = report['overall']
    terminations = '、'.join(f'{name} {count}' for name, count in sorted(overall['terminations'].items()))
    section = f"""
<section id="edge">
<h2>NavSafe-∞ · 原始 Alpamayo 2 Edge</h2>
<div class="table"><table>
<thead><tr><th>范围</th><th>计分／计划</th><th>DS</th><th>SR</th><th>DE（%）</th><th>Comfort</th></tr></thead>
<tbody>
{nav_row("团队全量", report["overall"])}
{nav_row("应用事件编辑", report["by_recipe"]["edited"])}
{nav_row("原始场景", report["by_recipe"]["unedited"])}
</tbody></table></div>
<p>原始 NVIDIA 权重通过发布版 SDK 推理。闭环使用六路 NuRec 虚拟相机、原版的 22 张图像时序、20 帧自车历史和 NavSafe 路线指令。以相同的 280 场景、seed 0、控制器和事件配方评测。共执行 {query["queries"]:,} 次决策，其中 {query["with_camera_padding"]:,} 次有开局图像补齐，{query["with_ego_padding"]:,} 次有开局自车历史补齐。</p>
<p>总体 DE 对 {overall["efficiency_cells"]} 个定义了相对效率的回合取均值。终止记录为 {terminations}。</p>
<p><a href="{BASE}/output/navsafe-edge/dlc-full280/ACCEPTANCE.json">验收 JSON</a> · <a href="{BASE}/output/navsafe-edge/dlc-full280/report.tsv">逐场景评分</a> · <a href="{BASE}/code/navsafe_edge_policy.py">视觉适配与相机配置</a></p>
</section>
"""
    return '<a href="#edge">原始 Edge 闭环</a>', section


def alpasim_diagnostics(rollouts):
    def scene_keys(path):
        with path.open(newline='') as manifest:
            return {(row['clip_id'], row['uuid'], row['event_t0_us']) for row in csv.DictReader(manifest)}

    team, paper = scene_keys(EVAL875), scene_keys(VAL441)
    shared = {f'{clip}@t0={start}' for clip, _, start in team & paper}
    common = [row for row in rollouts if row['scene_key'] in shared]
    other = [row for row in rollouts if row['scene_key'] not in shared]
    if (len(team), len(paper), len(shared), len(common), len(other)) != (875, 441, 173, 519, 2106):
        raise ValueError('Unexpected coverage of the Val441 intersection')

    def measures(rows):
        return {
            'scenes': len({row['scene_key'] for row in rows}),
            'rollouts': len(rows),
            'scene_score': statistics.fmean(row['score'] for row in rows),
            'clipped_progress': statistics.fmean(row['score_metrics']['progress_clipped_rel'] for row in rows),
            'relative_progress': statistics.fmean(row['score_metrics']['progress_rel'] for row in rows),
            'progress_loss': statistics.fmean(1.0 - row['score_metrics']['progress_score'] for row in rows),
            'hard_failure_loss': statistics.fmean(
                row['score_metrics']['progress_score'] - row['score'] for row in rows),
        }

    diagnostics = {
        'split_sources': [str(EVAL875), str(VAL441)],
        'eval875': measures(rollouts),
        'val441_intersection': measures(common),
        'eval875_outside_val441': measures(other),
    }
    (ALPA / 'split-diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    return diagnostics


def main():
    alpa = read(ALPA / 'ACCEPTANCE.json')
    nav = read(NAV / 'ACCEPTANCE.json')
    if (alpa['status'], alpa['scope'], alpa['coverage']) != ('SCORED', 'eval875', 2625):
        raise ValueError('Missing complete AlpaSim acceptance')
    if (nav['status'], nav['scope'], nav['planned']) != ('SCORED', 'full_test', 280):
        raise ValueError('Missing complete NavSafe acceptance')
    if alpa['protocol']['policy_variant'] != 'trace-privileged-2s' or alpa['protocol']['warmup_us'] != 1_700_000:
        raise ValueError('The first-stage report requires the revised privileged protocol')
    speed_scenes, control_scenes = map_inventory()
    summary = read(Path(alpa['metrics']['source']))
    diagnostics = alpasim_diagnostics(summary['rollouts'])
    overall = diagnostics['eval875']
    overlap = diagnostics['val441_intersection']
    puffer = {**alpa['metrics'], 'failure_counts': alpa['failure_counts']}
    nav_overall = nav['overall']
    categories = '、'.join(
        f'{name} {row["ability"]:.2%}' for name, row in nav['categories'].items())
    terminations = '、'.join(f'{name} {count}' for name, count in sorted(nav_overall['terminations'].items()))
    edge_link, edge_html = edge_section()
    DOCUMENT.parent.mkdir(parents=True, exist_ok=True)
    DOCUMENT.write_text(f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TRACE 第一批 · 闭环驾驶基线</title>
<style>
:root {{ color-scheme: light; --ink: #172a31; --muted: #4c6168; --accent: #14635c; --line: #d5e4e1; --paper: #fff; }}
* {{ box-sizing: border-box }}
body {{ margin: 0; color: var(--ink); background: #eef6f4; font: 16px/1.7 system-ui, "PingFang SC", sans-serif }}
.page {{ max-width: 82rem; margin: auto; padding: 2rem; display: grid; grid-template-columns: 11rem minmax(0, 1fr); gap: 2rem }}
nav {{ position: sticky; top: 2rem; align-self: start; border-left: 2px solid var(--line); padding: .2rem 1rem }}
nav a {{ display: block; margin: .65rem 0 }}
a {{ color: var(--accent); text-underline-offset: .18em }}
header, section {{ background: var(--paper); border: 1px solid var(--line); border-radius: 1rem; padding: clamp(1rem, 3vw, 2rem); margin-bottom: 1rem }}
header {{ background: #e3f3ee }}
h1, h2 {{ line-height: 1.3; margin: .25rem 0 .75rem }}
h1 {{ font-size: clamp(1.7rem, 4vw, 2.55rem) }}
.lead {{ font-size: 1.1rem; font-weight: 650 }}
.muted {{ color: var(--muted) }}
.table {{ overflow: auto }}
table {{ border-collapse: collapse; width: 100%; margin: .35rem 0; font-size: .93rem; min-width: 38rem }}
th, td {{ padding: .62rem .55rem; text-align: center; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; white-space: nowrap }}
thead th {{ background: #edf6f3 }}
th:first-child {{ text-align: left }}
summary {{ cursor: pointer; font-weight: 650 }}
details + details {{ margin-top: .75rem }}
code {{ font-family: ui-monospace, monospace; overflow-wrap: anywhere }}
@media(max-width: 45rem) {{ .page {{ display: block; padding: .8rem }} nav {{ position: static; margin-bottom: 1rem }} nav a {{ display: inline-block; margin: .15rem .7rem .15rem 0 }} }}
@media print {{ .page {{ display: block; padding: 0 }} nav {{ display: none }} }}
</style>
</head>
<body>
<div class="page">
<nav aria-label="报告目录">
<strong>TRACE · 第一批</strong>
<a href="#result">评测结果</a>
<a href="#alpasim">AlpaSim eval875</a>
<a href="#navsafe">NavSafe-∞</a>
{edge_link}
<a href="#review">复核材料</a>
</nav>
<main>
<header id="result">
<p class="muted">2026-12-10 · TRACE 第一批</p>
<h1>闭环驾驶基线</h1>
<p class="lead">PufferDrive 3.0 在团队 AlpaSim eval875 的 Scene Score 为 {puffer["Scene Score (0-1)"]:.4f}，责任事件间距为 {puffer["At-fault Incident Distance (km)"]:.3f} 公里。PDM-Closed 在团队 NavSafe-∞ 的 Driving Score 为 {nav_overall["driving_score_mean"]:.2f}，成功率为 {nav_overall["success_rate"]:.2%}。</p>
<p>AlpaSim 覆盖 875 场景、3 个种子和 2,625 个回合。NavSafe 覆盖 full_test 的 280 场景和 seed 0。各策略独立完成闭环，关键决策时刻的学生状态接管效果待实测。</p>
</header>
<section id="alpasim">
<h2>AlpaSim eval875 · PufferDrive 3.0</h2>
<div class="table"><table>
<thead><tr><th>策略</th><th>Scene Score</th><th>责任事件间距（km）</th><th>横向越出录制走廊</th><th>驶出路面</th><th>责任碰撞</th></tr></thead>
<tbody>{metric_table_rows({"PufferDrive 3.0": puffer})}</tbody>
</table></div>
<p>失败列为官方主失败原因，分母为 2,625 个回合。平均截断路线进度为 {overall["clipped_progress"]:.2%}。以满分为参照，进度项扣 {100 * overall["progress_loss"]:.2f} 分，责任碰撞、驶出路面和横向离开走廊共同清零了另 {100 * overall["hard_failure_loss"]:.2f} 分。</p>
<p>使用 Pisco Sour 指定的 <code>k_scaled_0036_1000</code>，并对所有回合核验了 1.7 秒接管。教师在两秒展开中逐帧读取其他参与者的记录轨迹，也读取自车状态、导航路线和地图几何。{speed_scenes}／875 个场景提供可核实的车道限速，{control_scenes}／875 个场景提供与车道关联的静态停车或让行标志。动态灯色缺省。团队 V5 导航、控制器和评测器用于闭环执行及计分。</p>
<p>Pisco Sour 表 2 的 87.7 分来自 Val441。按 clip ID、场景 UUID 和起点匹配，eval875 只覆盖其中 173 个场景。使用相同的团队配置，这部分 519 个回合的 Scene Score 是 {overlap["scene_score"]:.4f}。分数差仍包含论文与团队运行的地图转换、导航、执行器和评分配置差异，现有证据不足以量化各项的单独影响。<a href="https://arxiv.org/html/2611.37909v1#S5.SS2">Pisco Sour 表 2</a></p>
</section>
<section id="navsafe">
<h2>NavSafe-∞ · PDM-Closed</h2>
<div class="table"><table>
<thead><tr><th>范围</th><th>计分／计划</th><th>DS</th><th>SR</th><th>DE（%）</th><th>Comfort</th></tr></thead>
<tbody>
{nav_row("团队全量", nav_overall)}
{nav_row("应用事件编辑", nav["by_recipe"]["edited"])}
{nav_row("原始场景", nav["by_recipe"]["unedited"])}
<tr><th scope="row">官网 v0.2.0 参考</th><td>280 × 3</td><td>88.09</td><td>82.86%</td><td>283.53</td><td>84.93%</td></tr>
</tbody></table></div>
<p>分项能力分数为 {categories}，按各大类内事件类型成功率等权汇总。总体 DE 对 {nav_overall["efficiency_cells"]} 个定义了相对效率的回合取均值。终止记录为 {terminations}。编辑组和原始组由不同场景组成。</p>
<p>PDM-Closed 使用 NavSafe 原生规则规划器和上游评分代码，依照团队资产运行 LQR 和半反应式背景交通。上游 recipe 为 62 个场景启用事件编辑，编辑场景使用 <code>navsafe</code> 交通模式。团队运行使用 NuRec 26.10 和 seed 0，公开参考使用 3 个种子及发布协议。<a href="https://navsafe-vail.github.io/#leaderboard">NavSafe 榜单</a></p>
</section>
{edge_html}
<section id="review">
<h2>复核材料</h2>
<details open>
<summary>清单、原始结果与复跑入口</summary>
<ul>
<li>路径与共享资产。<a href="../../../README.md">TRACE README</a> · <a href="{BASE}/PLAN.md">任务包</a></li>
<li>AlpaSim 全量及单种子回执。<a href="{BASE}/output/privileged875/scored/ACCEPTANCE.json">验收 JSON</a> · <a href="{BASE}/output/privileged875/scored/official/results-summary.json">逐回合评分</a> · <a href="{BASE}/output/privileged875/scored/map-inventory.json">地图输入清单</a> · <a href="{BASE}/output/privileged875/scored/split-diagnostics.json">与 Val441 重合场景的评分</a> · <a href="{BASE}/output/privileged875/dlc-gate-scored/ACCEPTANCE.json">DLC 验收</a></li>
<li>NavSafe 场景、评分与对拍。<a href="{BASE}/output/navsafe/ops/inventory.json">280 场景清单</a> · <a href="{BASE}/output/navsafe/dlc-native-full280/ACCEPTANCE.json">验收 JSON</a> · <a href="{BASE}/output/navsafe/dlc-native-full280/report.tsv">逐场景评分</a> · <a href="{BASE}/output/navsafe/ops/dsw-dlc-parity.json">DSW／DLC 对拍</a></li>
<li>运行入口。<a href="{BASE}/code/run_team.sh">AlpaSim</a> · <a href="{BASE}/code/navsafe_eval.py">NavSafe</a> · <a href="{BASE}/code/navsafe_score.py">NavSafe 汇总</a></li>
</ul>
</details>
<details>
<summary>接入与执行口径</summary>
<p>DLC <code>dlc1eyurd7t0qa1g</code> 按公共池核实身份并绑定，AlpaSim 使用 48 个 CPU 仿真进程，NavSafe 使用 16 条 NuRec 服务与评测流水。NavSafe 适配将旧 RPC 服务名映射为团队 NuRec 服务名，并沿用上游状态策略的 RGB 省略开关。两个跨 DSW 与 DLC 对拍用例的自车状态与分数一致，16 个 NavSafe 冒烟场景与全量运行的分数及终止判据一致。<a href="{BASE}/output/ops/bind-dlc1eyurd7t0qa1g.log">绑定回执</a> · <a href="{BASE}/output/navsafe/ops/nurec-26.10-namespace.patch">RPC 适配</a></p>
</details>
</section>
</main>
</div>
</body>
</html>
""", encoding='utf-8')
    print(DOCUMENT)


if __name__ == '__main__':
    main()
