"""Keep the sampled parity gates isolated from the submitted formal workers."""
from pathlib import Path

CODE=Path(__file__).resolve().parent
SOURCES={
    "s0_feedback_v3": "gate_translation_exact_v1",
    "s0_feedback_candidate_batch_v1": "gate_translation_batch_v1",
    "mixed_feedback_v2": "gate_mixed_exact_v1",
    "mixed_feedback_candidate_batch_v1": "gate_mixed_batch_v1",
}
for src,dest in SOURCES.items():
    t=(CODE/(src+".py")).read_text()
    old='    indices = indices[args.rank::args.world]'
    assert old in t
    t=t.replace(old,'''    if args.sample is not None:
        assert args.mode=="gate16"
        indices=common.read(args.sample)["indices"]
    indices = indices[args.rank::args.world]''')
    old='    total = sum(len(range(r, 64 if args.mode == "gate16" else 115434, world))'
    assert old in t
    t=t.replace(old,'''    count = len(common.read(args.sample)["indices"]) if args.sample is not None else (64 if args.mode=="gate16" else 115434)
    total = sum(len(range(r, count, world))''')
    old='            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,'
    assert old in t
    t=t.replace(old,'''            if args.sample is not None:
                command += ["--sample", str(args.sample)]
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,''')
    t=t.replace('    p.add_argument("--rank", type=int, default=0)',
        '    p.add_argument("--sample", type=Path)\n    p.add_argument("--rank", type=int, default=0)')
    p=CODE/(dest+".py")
    assert not p.exists()
    compile(t,str(p),"exec")
    p.write_text(t)
