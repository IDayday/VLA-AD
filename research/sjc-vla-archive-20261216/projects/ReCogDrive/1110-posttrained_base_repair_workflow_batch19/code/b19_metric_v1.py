"""Unchanged official v2 scoring, routed to each updated Base's actual raw states."""
from b19_common import *
import importlib.util
METRIC = None
BRANCH = None

def initialize(branch):
    global METRIC, BRANCH
    setup('v2_metric/' + branch + '/' + str(os.getpid()), 'v2')
    BRANCH = branch
    path = ROOT / 'frozen/protocol_v1/b13_v2_metric.py'
    spec = importlib.util.spec_from_file_location('b13_v2_metric', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['b13_v2_metric'] = module
    spec.loader.exec_module(module)
    module.IL = branch_root(branch) / 'baseline_context'
    module.initialize()
    METRIC = module

def score(job):
    assert METRIC is not None and BRANCH in BRANCHES
    assert Path(job['case']['baseline_root']) == branch_root(BRANCH) / 'baseline_context/scores'
    return METRIC.score(job)

def bundle(job):
    assert METRIC is not None
    return METRIC.score_bundle(job)
