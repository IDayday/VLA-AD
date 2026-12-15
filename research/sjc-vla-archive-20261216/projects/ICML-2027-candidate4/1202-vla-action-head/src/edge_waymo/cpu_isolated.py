"""Use a separate output namespace for a small CPU-only evaluation of frozen DLC features."""

import argparse

from common import OUT, read, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("infer", "score", "compare"))
    p.add_argument("arm", nargs="?")
    options = p.parse_args()
    original = OUT / "extensions"
    isolated = OUT / "extensions-dsw-cpu"
    isolated.mkdir(exist_ok=True)
    reference = original / "dlc"
    features = isolated / "dlc"
    try:
        features.symlink_to(reference, target_is_directory=True)
    except FileExistsError:
        pass
    if features.resolve() != reference.resolve():
        raise ValueError("CPU-only isolation must read the exact accepted DLC feature manifest")
    manifest = reference / "features-complete.json"
    parity = read(reference / "independent-parity.json")
    if parity["status"] != "WOD_REPLAY_COMPLETE_BINARY_PARITY" or parity["manifest_sha256"] != sha(manifest):
        raise ValueError("DLC cache has not passed independent tensor parity")
    if options.phase == "compare":
        import compare_replay

        compare_replay.ROOT = isolated
        compare_replay.compare()
    else:
        if options.arm not in ("g2-drivor", "six-components-guard", "paired-m00", "absolute-m00", "drivor-mean"):
            p.error("one of the five registered arms is required")
        import extension_heads

        location = isolated / "heads" / options.arm
        location.mkdir(parents=True, exist_ok=True)
        original_lock = original / "heads" / options.arm / "freeze.json"
        model_lock = location / "freeze.json"
        if not model_lock.exists():
            model_lock.symlink_to(original_lock)
        if model_lock.resolve() != original_lock.resolve():
            raise ValueError("CPU-only extension isolation must use the existing signed weights")
        extension_heads.ROOT = isolated
        operation = extension_heads.infer if options.phase == "infer" else extension_heads.score
        operation(options.arm, "dlc")


if __name__ == "__main__":
    main()
