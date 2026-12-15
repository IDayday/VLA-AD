"""Reuse the first-stage statistics for every late language block."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE.parent / "code"))
import analyze as first
from prepare import POSITIONS, WORK as FIRST_WORK, read, write

WORK = PHASE / "work"
OUTPUT = WORK / "analysis"
LAYERS = list(range(16, 32))


def load(directory, items, sides, phase_one):
    output = {}
    assert {p.stem for p in directory.glob("*.npz")} == set(items)
    assert {p.stem for p in directory.glob("*.json")} == set(items)
    for token,item in items.items():
        with np.load(directory / f"{token}.npz") as f, np.load(phase_one / f"{token}.npz") as a:
            assert list(f["layers"]) == LAYERS and list(f["positions"]) == list(POSITIONS)
            sides_observed = list(f["sides"])
            assert set(sides_observed) == set(sides) == set(a["sides"])
            values = f["vectors"][[sides_observed.index(s) for s in sides]]
            np.testing.assert_array_equal(values[:, -1], a["vectors"][[list(a["sides"]).index(s) for s in sides]])
        assert values.shape == (len(sides),16,4,2560) and np.isfinite(values).all()
        with (directory / f"{token}.json").open() as f:
            receipt = read(Path(f.name))
        assert receipt == read(phase_one / f"{token}.json")
        assert receipt["token"] == token and receipt["input_hash"] == item["input_hash"]
        output[token] = values
    return output


def fit_layer(layer, manifest, tokens, vectors, diagnostic):
    out = OUTPUT / f"layer-{layer}"
    out.mkdir(exist_ok=True)
    first.STATS = out
    details = []
    stats = {}
    idx = {t:i for i,t in enumerate(tokens)}
    for group, members in manifest["groups"].items():
        samples = vectors[[idx[t] for t in members], :, layer-16].astype(np.float64)
        difference = (samples[:,1] - samples[:,0]).transpose(1,0,2).copy()
        stats[group] = first.run_group(int(group), members, difference, manifest["rows"],
                                       diagnostic, manifest["controls"], details)
    with (out / "scene-projections.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["pairs","position","scene_token","driving_log","failure_class","token_delta","delta_norm",
                         "full_dot","full_cosine","leave_log_out_dot","leave_log_out_cosine",
                         "leave_log_out_energy5","squared_norm"])
        writer.writerows(details)
    write(out / "geometry.json", stats)
    print(f"Analyzed layer {layer} ({len(stats)*len(POSITIONS)} configurations)", flush=True)


def main():
    manifest = read(FIRST_WORK / "manifest.json")
    audit = read(WORK / "formal/acceptance.json")
    assert (audit["status"],audit["pairs"],audit["controls"],audit["cards"],audit["layers"]) == ("accepted",156,16,16,LAYERS)
    main_vectors = load(WORK / "formal/main", manifest["rows"], ("original","corrected"), FIRST_WORK / "formal/main")
    diagnostic = load(WORK / "formal/controls", manifest["controls"], ("original","paraphrase","target"),
                      FIRST_WORK / "formal/controls")
    tokens = sorted(main_vectors)
    vectors = np.stack([main_vectors[t] for t in tokens])
    OUTPUT.mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT / "representations.npz", tokens=tokens, layers=LAYERS,
                        positions=POSITIONS, sides=["original","corrected"], vectors=vectors)
    with ProcessPoolExecutor(max_workers=4) as executor:
        fits = [executor.submit(fit_layer, l, manifest, tokens, vectors,
                                {t: v[:,l-16] for t,v in diagnostic.items()}) for l in LAYERS]
        for fit in fits:
            fit.result()
    old = read(FIRST_WORK / "analysis/geometry.json")
    new = read(OUTPUT / "layer-31/geometry.json")
    for group in manifest["groups"]:
        for p in POSITIONS:
            for name in ("same_way","mean_cosine","cumulative"):
                np.testing.assert_allclose(old[group]["sites"][p]["full"][name],
                                           new[group]["sites"][p]["full"][name], atol=1e-10)
    write(OUTPUT / "acceptance.json", {"status":"accepted", "pairs":156, "controls":16, "layers":LAYERS,
                                      "configurations":512,"layer_31_tensor_parity":172,
                                      "layer_31_full_metrics_match":32})


if __name__ == "__main__":
    main()
