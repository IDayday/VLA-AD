"""Native crossing-lane rendering with the resident multi-menu Qwen path."""

import argparse
import gc
from itertools import groupby
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qwen_cohort import PILOT, digest, read, write_local
import world_gap_shift as runtime
from world_crossing_inputs import MANIFEST, ROOT, load_cases
from world_motion_render import NativePoseRejected, render_motion
from world_view_inputs import require


RENDERED = ROOT / "rendered"
OUT = PILOT / "results/world-crossing"


def render_cases(cases):
    import qwen_hugsim as core
    import torch
    from world_view_render import configure, start_environment
    from world_view_qwen import valid_shared_focal

    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind the explicitly assigned accelerator")
    configure(core, 0, "world-crossing")
    RENDERED.mkdir(parents=True, exist_ok=True)
    scratch = PILOT / "tmp/world-crossing/scenes"
    scratch.mkdir(parents=True, exist_ok=True)
    manifest_sha = digest(MANIFEST)
    for pair, rows in groupby(cases, key=lambda x: x["pair_id"]):
        environment = None
        with TemporaryDirectory(prefix=f"{pair}-", dir=scratch) as local:
            try:
                for case in rows:
                    target = RENDERED / case["id"]
                    case_sha = runtime.case_digest(case)
                    identity = {"case_id": case["id"], "pair_id": pair, "case_sha256": case_sha,
                                "manifest_sha256": manifest_sha, "design_name": "world-crossing"}
                    if target.exists():
                        failed = (target / "RENDER_FAILED.json").is_file()
                        record = read(target / ("RENDER_FAILED.json" if failed else "RENDER.json"))
                        require(all(record[key] == value for key, value in identity.items())
                                and (failed or record["frames_sha256"] == digest(target / "frames.zip")),
                                "Original crossing receipt changed during resume")
                        print(f"{case['id']}: verified_existing", flush=True)
                        continue
                    if environment is None:
                        torch.cuda.reset_peak_memory_stats()
                        environment = start_environment(core, case, Path(local))
                    with TemporaryDirectory(prefix=f".{case['id']}-", dir=RENDERED) as tmp:
                        staging = Path(tmp) / "case"
                        staging.mkdir()
                        try:
                            rendered = render_motion(core, case, staging, environment)
                        except NativePoseRejected as error:
                            (staging / "frames.zip").unlink(missing_ok=True)
                            write_local(staging / "RENDER_FAILED.json", {**identity, "reason": str(error)})
                            status = "native_prefix_excluded"
                        else:
                            write_local(staging / "RENDER.json", {**rendered, **identity})
                            status = "endpoint_exact" if valid_shared_focal(rendered) else "endpoint_mismatch"
                        staging.replace(target)
                    environment = environment[0], 0.0, environment[2]
                    print(f"{case['id']}: {status}", flush=True)
            finally:
                if environment is not None:
                    environment[0].close()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "infer", "accept"))
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    require(args.command != "accept" or args.cases is None, "Acceptance must cover the whole crossing board")
    cases = load_cases(args.cases)
    if args.command == "render":
        render_cases(cases)
    else:
        with patch.multiple(runtime, OUT=OUT, RENDERED=RENDERED, ROOT=ROOT, MANIFEST=MANIFEST):
            {"infer": runtime.run_qwen, "accept": runtime.accept}[args.command](cases)


if __name__ == "__main__":
    main()
