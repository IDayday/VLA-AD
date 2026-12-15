"""Append independent full-population acceptance after both final metrics."""
from vis_common_v1 import *
from vis_dispatch_prepare_and_train_v2 import submit


def main():
    graph = read(ROOT / 'resources/FULL_EVALUATION_DAG_V1.json')
    rows = []
    for model in graph['models']:
        mode = model['mode']; key = mode.lower()
        ident = submit('b16_vis_k32_' + key + '_science_accept_v1', 0, 12, 96,
            model['final_population_metrics'],
            [ROOT / 'code/vis_common_v1.py', ROOT / 'code/vis_accept_model_v1.py'],
            [ROOT / 'code/vis_accept_model_v1.py', '--mode', mode])
        rows.append(dict(mode=mode, task=ident))
    save(ROOT / 'resources/INDEPENDENT_SCIENCE_ACCEPTANCE_DAG_V1.json', dict(
        status='SUBMITTED_VISUAL_FULL_SCIENCE_ACCEPTANCE', time=stamp(), models=rows, CPU_priority=39,
        deployment_and_report_remain_required=True))


if __name__ == '__main__':
    main()
