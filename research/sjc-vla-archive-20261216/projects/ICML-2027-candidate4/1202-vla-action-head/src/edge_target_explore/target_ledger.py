"""Collect native target-selection trials and preserve each exact action submission."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path


TASK = Path(__file__).resolve().parents[2]
RUNTIME = TASK / "runtime"
OUTPUT = TASK / "results/evening-scorecard/target-selection"
MANIFESTS = {
    "Equal planar displacement control for v1 temporal correction": "edge-target-explore/human-v1-endpoint-equal-rms/TEST/v1/complete.json",
    "Strong v1 correction with a fixed endpoint, paired with uniform correction": "edge-target-explore/human-v1-endpoint-transfer/TEST/v1/complete.json",
    "Narrow v1 eligibility at fixed one-third human correction": "edge-external/human-a-narrow-margin/TEST/v1/complete.json",
    "V1-only human reference with stronger transfer interpolation": "edge-target-explore/human-a-v1-hug-only/TEST/v?/complete.json",
    "Physical interpolation bounds and matched six-head v2 argmax": "edge-target-explore/human-b-bounded-interpolation/TEST/v?/complete.json",
    "Endpoint-preserving correction with identical v2 winner selection": "edge-target-explore/human-b-endpoint-control/TEST/v?/complete.json",
    "Common human reference, v2-only or joint hard selection": "edge-target-explore/human-navhard-columns/TEST/native/complete.json",
    "Common human reference, joint score with intermediate interpolation": "edge-target-explore/human-anchor-alpha/TEST/v?/complete.json",
    "Common human reference, complementary v2 on v2-only hard policies": "edge-target-explore/human-v2-reactive-transfer/fixed-hard-v2/complete.json",
    "Common human reference, v2-only selection and interpolation": "edge-target-explore/human-v2-reactive-transfer/TEST/v?/complete.json",
    "Two scorer replacements on the same six hard proposals": "edge-target-explore/navhard-two-scorer-factorial/target/TEST/v1-*/complete.json",
    "Common human reference, v1-only six-head settings": "edge-target-explore/human-same-anchor-ab/initial/TEST/v?/complete.json",
    "Common human reference, selected A complementary v2": "edge-target-explore/human-same-anchor-ab/selected-transfer/v2/complete.json",
    "Six-generator raw v1 argmax as a matched control": "edge-target-explore/human-same-anchor-ab/v1-argmax-control/v1/complete.json",
    "Initial protocol readouts": "edge-target-explore/NAVTEST/v?/complete.json",
    "Behavior reference replacements": "edge-target-explore/anchor-probe/NAVTEST/v?/complete.json",
    "Lower interpolation of the imitation reference": "edge-target-explore/bc-less-pull/NAVTEST/v?/complete.json",
    "Complementary protocol on released A/B": "edge-target-explore/stage-ab-cross/*/v?/complete.json",
    "Expanded training source and matched replay": "edge-target-explore/bc-expansion/NAVTEST/v?/complete.json",
    "Continued imitation of G2 or matched recordings": "edge-external/bc-g2-teacher-continuation/official/TEST/native-v?/complete.json",
    "Pure native labels at two source sizes, matched seeds": "edge-target-explore/native-label-scale/official/*/v?/complete.json",
    "Source-fitted and uniform slot orders at fixed eligible count": "edge-target-explore/bc-fixed-slot-prior/NAVTEST/v?/complete.json",
    "Permutation of proposal scores and masks": "edge-target-explore/bc-score-permutation/NAVTEST/v?/complete.json",
    "Source recovery references": "edge-target-explore/recovery-anchor-probe/NAVTEST/v?/complete.json",
    "Source support and imitation fallback": "edge-target-explore/bc-source-guard/NAVTEST/v?/complete.json",
    "Matched source offset demonstrations": "edge-target-explore/bc-paired-offset/NAVTEST/v?/complete.json",
    "Students of three matched teachers": "edge-external/gtrs-teacher/matched-students/official/TEST/native-v?/complete.json",
    "GTRS student readouts": "edge-external/gtrs-teacher/matched-students/v2-readout-selection/official/TEST/native-v?/complete.json",
    "Component-supervised near-tie ranking": "edge-external/gtrs-appended-learning/native-dac-tie/official/TEST/native-v?/complete.json",
    "DrivoR reference with the same one-fifth readout": "edge-external/gtrs-teacher/matched-students/matched-drivor-a20/official/TEST/native-v?/complete.json",
    "Clearance of the executed command": "edge-external/source-road-clearance/composed/official/TEST/native-v?/complete.json",
    "Higher interpolation of the imitation reference": "edge-target-explore/bc-more-pull/NAVTEST/v?/complete.json",
    "Imitation on the reference or issued command": "edge-external/executed-readout-training/official/TEST/native-v?/complete.json",
    "Intensities of executed-action imitation": "edge-external/executed-readout-intensity/official/TEST/native-v?/complete.json",
    "Crossed reference for slot choice and final correction": "edge-external/executed-readout-cross/official/TEST/native-v?/complete.json",
    "Complementary v2 scoring of the highest v1 six-generator actor": "edge-target-explore/navhard-six-drivor/top-v1-fallback/v?/complete.json",
    "Native shifted-state or recorded-error supervision of four complete commands": "edge-target-explore/navhard-offset-recovery-four/target-exploratory/TEST/v?/complete.json",
    "Source-trained visual selector, one exploratory target readout": "edge-target-explore/navhard-command-selector/target-exploratory-vision-hard/TEST/v?/complete.json",
    "Reference mixture and eligibility crossed at fixed six-generator hard execution": "edge-target-explore/navhard-six-anchor-factorial/TEST/v1-e*/complete.json",
    "Source-reactive six-generator DrivoR readouts": "edge-target-explore/navhard-six-drivor/TEST/v?*/complete.json",
    "Six-generator hard mean with the same reference": "edge-target-explore/six-hard-closure/NAVTEST/v?/complete.json",
    "Multiple generators": "edge-external/proposal-ensemble/official/TEST/native-v?/complete.json",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def collect(rehash=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trials, shared_scores, files = [], {}, {}
    seen_receipts = set()
    for family, pattern in MANIFESTS.items():
        for path in sorted(RUNTIME.glob(pattern)):
            if path in seen_receipts:
                raise ValueError(f"Native receipt registered under two comparison families: {path}")
            seen_receipts.add(path)
            native = json.loads(path.read_bytes())
            version = native["protocol"]
            if (not native["full_split_covered"] or native["split"] != "TEST" or native["scenes"] != 12146
                    or version not in ("v1", "v2") or set(native["models"]) != set(native["predictions"])):
                raise ValueError(f"Incomplete or irregular NAVTEST receipt: {path}")
            receipt_hash = digest(path)
            for name, prediction in native["predictions"].items():
                model = native["models"][name]
                ec = model["metric_counts"].get("two_frame_extended_comfort")
                ec_expected = 10040 if version == "v2" else None
                if ec != ec_expected or not 0 <= model["value"] <= 100:
                    raise ValueError(f"Invalid native score or cross-frame coverage: {name}")
                fingerprint = prediction["sha256"]
                pointer = Path(prediction["file"])
                if rehash and pointer not in files:
                    files[pointer] = digest(pointer)
                if rehash and files[pointer] != fingerprint:
                    raise ValueError(f"The recorded physical submission changed: {name}")
                equal = shared_scores.setdefault((version, fingerprint), model["value"])
                if abs(equal - model["value"]) > 1e-8:
                    raise ValueError(f"Identical NAVTEST commands have different {version} scores")
                trials.append({"family": family, "arm": name, "protocol": version, "score": model["value"],
                               "coverage": native["scenes"], "valid_ec": ec, "forecast_sha256": fingerprint,
                               "forecast_file": str(pointer.relative_to(TASK)), "receipt_sha256": receipt_hash,
                               "receipt": str(path.relative_to(TASK))})
    if not trials:
        raise ValueError("No complete target-selection trials")
    csv_path = OUTPUT / "official-navtest.csv"
    temp = csv_path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=trials[0].keys())
        writer.writeheader()
        writer.writerows(trials)
    temp.replace(csv_path)
    per_protocol = {}
    for version in ("v1", "v2"):
        rows = [item for item in trials if item["protocol"] == version]
        per_protocol[version] = {"native_evaluations": len(rows),
                                 "distinct_forecasts": len({r["forecast_sha256"] for r in rows}),
                                 "highest_observed": max(rows, key=lambda r: r["score"])}
    path = OUTPUT / "summary.json"
    old = json.loads(path.read_bytes()) if path.is_file() else {}
    receipt = {"scope": "Post-authorization NAVTEST studies in the listed families. Distinct forecast counts use the SHA-256 of the serialized submission file. Evaluations count one complete arm and protocol. Cross-benchmark identity additionally requires the deployed weights and readout.",
               "families": sorted({r["family"] for r in trials}), "table_sha256": digest(csv_path),
               "protocols": per_protocol, "action_files_rehashed": bool(rehash or
               (old.get("table_sha256") == digest(csv_path) and old.get("action_files_rehashed")))}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temp.replace(path)
    for version, item in per_protocol.items():
        print(version, item["native_evaluations"], item["distinct_forecasts"],
              item["highest_observed"]["arm"], item["highest_observed"]["score"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rehash", action="store_true", help="independently compare each recorded prediction file to the native manifest")
    collect(p.parse_args().rehash)
