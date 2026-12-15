import json
import sys

import pytest

from training.composition import train


def test_rejected_fit_reports_the_frozen_diagnostic_across_splits(tmp_path, monkeypatch):
    # This degenerate head always recenters small movements and must fail.
    rows = [
        dict(photo=i, split=split, target=label, base="left", features=[.1])
        for i, split in enumerate(("train", "dev", "test"))
        for label in train.LABELS
    ]
    monkeypatch.setattr(train, "collect", lambda *args: rows)
    monkeypatch.setattr(train, "fit", lambda rows: dict(coefficients=[0.], bias=1., max_shift=.14))
    output = tmp_path / "eligible.json"
    monkeypatch.setattr(sys, "argv", ["train", "--directory", str(tmp_path), "--output", str(output)])
    with pytest.raises(SystemExit, match="selection criteria failed"):
        train.main()
    report = json.loads((tmp_path / "report.json").read_text())
    assert not output.exists()
    assert json.loads((tmp_path / "candidate.json").read_text())["threshold"] == 0.
    for split in ("train", "dev", "test", "blind"):
        assert report[split]["base"]["correct"]["left"] > report[split]["candidate"]["correct"]["left"]
        assert report[split]["candidate"]["correct"]["hold"] > report[split]["base"]["correct"]["hold"]
