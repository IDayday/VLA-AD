"""Freeze the matched B22 training kernels with audited B23 path and K changes."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B22 = ROOT.parent / "1115-cold_start_posttraining_comparison_batch22/stage2_s0_feedback_v1"
OUT = ROOT / "frozen/workflow_v1"


def source_digest(content):
    return hashlib.sha256(content.encode()).hexdigest()


def build():
    OUT.mkdir(parents=True, exist_ok=False)
    files = []

    def copy(name, changes=(), source=None):
        source = source or B22 / "code" / name
        original = source.read_text()
        content = original
        for old, new in changes:
            if old not in content:
                raise ValueError((name, old))
            content = content.replace(old, new)
        compile(content, str(OUT / name), "exec")
        (OUT / name).write_text(content)
        files.append(dict(file=name, source=str(source), source_sha256=source_digest(original),
                          sha256=source_digest(content), changes=[list(c) for c in changes]))

    copy("b21_common_v1.py", [
        ("ROOT=Path(__file__).resolve().parents[1]", "ROOT=Path(__file__).resolve().parents[2]"),
        ("W=ROOT.parents[1]", "W=ROOT.parent"),
        ("GROUP='b22_s0_feedback_v1'", "GROUP='b23_workflow_v1'\nKERNELS=Path(__file__).resolve().parent\nB22=W/'1115-cold_start_posttraining_comparison_batch22/stage2_s0_feedback_v1'"),
    ])
    copy("b21_native_setup_v1.py", [
        ("folder=ROOT/'frozen/main_train_v1'", "folder=B22/'frozen/main_train_v1'"),
        ("b13_common.environment('b21/'+label,kind)", """# Unrelated/shared source files remain read-only. Per-rank scratch is local.
    if not getattr(b13_common.environment, '_b23_local_cache', False):
        import tempfile
        original = b13_common.environment
        scratch = tempfile.TemporaryDirectory(prefix='b23_workflow_', dir='/tmp')
        def environment(label, kind='legacy'):
            original(label, kind)
            for key in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR'):
                directory = Path(scratch.name) / key.lower()
                directory.mkdir(exist_ok=True)
                os.environ[key] = str(directory)
            os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
        environment._b23_local_cache = True
        b13_common.environment = environment
    b13_common.environment('workflow_v1/'+label,kind)"""),
    ])
    copy("b23_data.py", [
        ("assert self.delta.shape==(len(self.meta['rows']),self.candidates,384)", """\n  expected=(len(self.meta['rows']),self.candidates,384)
  if self.delta.ndim == 2:
   assert self.delta.shape == expected[1:]
   self.delta=np.broadcast_to(self.delta, expected)
  assert self.delta.shape==expected"""),
    ], source=B22 / "frozen/main_train_v1/b13_il_core.py")
    copy("b21_A_train_v2.py", [("from b13_v1_core import Data,make_model", "from b23_data import Data,make_model")])
    copy("b21_A_job_v3.py", [
        ("ROOT/'code/b21_A_train_v2.py'", "KERNELS/'b21_A_train_v2.py'"),
        ("ROOT/'resources/TRAINING_METRIC_SCHEMA_V1.json'", "B22/'resources/TRAINING_METRIC_SCHEMA_V1.json'"),
        ("total*33", "total*(cfg['K']+1)"),
    ])
    for name in ["b21_pair_worker_v1.py", "b21_pair_worker_v2.py"]:
        copy(name)
    copy("b21_prediction_v1.py", [
        ("from b13_v1_core import Data,make_model", "from b23_data import Data,make_model"),
        ("        assert path.resolve().is_relative_to(ROOT/cfg['name'].removeprefix('B21_'))",
         "        assert ref(path)==read(cfg['reused_A'])['weights'] if cfg.get('reused_A') else path.resolve().is_relative_to(ROOT)"),
        ("(0,33,8,3)", "(0,cfg['K']+1,8,3)"),
        ("(len(selected),33,8,3)", "(len(selected),cfg['K']+1,8,3)"),
        ("len(selected)*33*3", "len(selected)*(cfg['K']+1)*3"),
        ("len(ids)*33*3", "len(ids)*(cfg['K']+1)*3"),
    ])
    copy("b21_F_train_v2.py", [
        (";torch.manual_seed(20261027)", ""),
        ("cfg=read(a.config);assert cfg['seed']==20261027 and cfg['K']==32",
         "cfg=read(a.config);torch.manual_seed(cfg['seed']);candidates=cfg['K']+1"),
        ("Path(cfg['workflow_root'])/'predictions'/cfg['name']/'TRAIN_TUNE/COMPLETE.json'",
         "Path(cfg.get('train_prediction', Path(cfg['workflow_root'])/'predictions'/cfg['name']/'TRAIN_TUNE/COMPLETE.json'))"),
        ("ROOT/'shared_prefix/scenes_v1/COMPLETE.json'", "Path(cfg['scene_prefix'])"),
        ("torch.triu_indices(33,33,1", "torch.triu_indices(candidates,candidates,1"),
        ("seed=20261027,epochs", "seed=cfg['seed'],epochs"),
        ("local_exposures*33", "local_exposures*candidates"),
        ("executed_exposures*33", "executed_exposures*candidates"),
    ])
    copy("b21_F_job_v2.py", [
        ("ROOT/'code/b21_F_train_v2.py'", "KERNELS/'b21_F_train_v2.py'"),
        ("ROOT/'resources/TRAINING_METRIC_SCHEMA_V1.json'", "B22/'resources/TRAINING_METRIC_SCHEMA_V1.json'"),
        ("candidate_exposures=33*exposures", "candidate_exposures=(cfg['K']+1)*exposures"),
    ])
    copy("b21_F_choices_v2.py", [
        ("return [frozen['epoch']]", "return sorted({frozen['epoch'], 4}) if a.population=='TEST' else [frozen['epoch']]"),
        ("    prefix=read(a.scene_prefix or ROOT/'shared_prefix/scenes_v1/COMPLETE.json')",
         "    prefix=read(a.scene_prefix or cfg['scene_prefix'])"),
        ("weight_root.resolve().is_relative_to(ROOT/cfg['name'].removeprefix('B21_'))", "weight_root.resolve().is_relative_to(ROOT)"),
        ("(0,33", "(0,cfg['K']+1"),
        ("(len(selected),33", "(len(selected),cfg['K']+1"),
        ("all_33_candidates_jointly_scored=True", "all_candidates_jointly_scored=True,candidates=cfg['K']+1"),
    ])
    copy("b21_F_freeze_v1.py")
    (OUT / "SOURCE_TRANSFORMS.json").write_text(json.dumps(files, indent=2) + "\n")


if __name__ == "__main__":
    build()
