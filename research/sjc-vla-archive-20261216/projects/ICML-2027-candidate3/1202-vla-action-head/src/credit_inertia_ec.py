"""Actor-free per-candidate EC exchange for the strict previous-VLA reference."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np

from credit_inertia import CACHE, DEV, Tracker, identity, load_menu, metadata, publish, read, shift, visible_history
from tracking_geometry import SUPRIM, SUPRIM_VOCAB_SHA256


def strict_mask(tracker, history, current_states, action_id, prior_token, eligible=True):
    old, now = history[-2:]
    overlap = shift(old, now)
    if not eligible or action_id < 0 or not overlap or not shift(history[-3], old):
        return np.ones(len(current_states), dtype=bool), False
    if old.token != prior_token or action_id >= len(tracker.vocabulary):
        raise ValueError("Strict EC reference belongs to a different preceding observed tick")
    reference = tracker.run(old, tracker.vocabulary[action_id:action_id + 1])
    return tracker.comfort_matrix(reference, current_states, overlap)[0], True


def write(directory, scope, menu, ec, supported, tokens, prior_tokens, prior_ids, menu_file, history_file):
    count = len(tokens)
    if ec.shape != (count, 64) or supported.shape != (count,) or menu.shape != ec.shape or not ec[~supported].all():
        raise ValueError("No-reference rows must have exactly one common penalty for the entire K64")
    safe_tokens = np.where(supported, prior_tokens, "")
    safe_ids = np.where(supported, prior_ids, -1).astype(np.int16)
    if (safe_ids[supported] < 0).any() or menu.dtype.kind not in "iu":
        raise ValueError("A strict EC proof lacks a physical previous command or native menu identity")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "menu-ec.npz"
    temp = directory / "menu-ec.pending.npz"
    np.savez_compressed(temp, token=np.asarray(tokens), ids=menu, ec=ec.astype(bool), has_reference=supported.astype(bool),
                        previous_token=safe_tokens, previous_action_id=safe_ids)
    temp.replace(path)
    proof = {"status": "PASS", "scope": scope, "rows": count, "budget": 64, "sha256": identity(path),
             "with_reference": int(supported.sum()), "ordered_menu_sha256": identity(menu_file),
             "previous_vla_sha256": identity(history_file), "vocabulary_sha256": SUPRIM_VOCAB_SHA256,
             "vocabulary_path": str(SUPRIM / "test_8192_kmeans.npy"), "interval": 0.1,
             "absence": "entire row passes EC; empty previous token; previous_action_id = -1"}
    publish(directory / "PASS.json", proof)


def begin():
    global TRACK
    TRACK = Tracker()


def one_log(indexes):
    result = []
    for i in indexes:
        ticks = visible_history(ROWS[i])
        current = TRACK.run(ticks[-1], TRACK.vocabulary[MENU["ids"][i]])
        passes, valid = strict_mask(TRACK, ticks, current, int(PREVIOUS[i]), PREVIOUS_TOKENS[i])
        result.append((i, passes, valid))
    return result


def dev(workers):
    global ROWS, MENU, PREVIOUS, PREVIOUS_TOKENS

    base = CACHE / "TUNE-dev"
    folder = base / "current"
    MENU = load_menu(folder)
    tokens = read(DEV)["tokens"]
    if MENU["token"].tolist() != tokens or len(tokens) != 1577:
        raise ValueError("Strict history must share the accepted development K64 and tokens")
    inputs = read(base / "previous/PASS.json")
    source = base / "previous/previous.npz"
    if (inputs["status"], inputs["scope"], inputs["sha256"], inputs["uses_older_than_current_history"]) != (
            "PASS", "TUNE-dev", identity(source), False):
        raise ValueError("The predecessor policy was not reconstructed within the development request")
    with np.load(source, allow_pickle=False) as src:
        if src["token"].tolist() != tokens:
            raise ValueError("Wrong development token and old action correspondence")
        PREVIOUS, PREVIOUS_TOKENS = src["action_id"], src["previous_token"]
    data = metadata("TUNE-dev")
    ROWS = [data[token] for token in tokens]
    logs = defaultdict(list)
    for i, row in enumerate(ROWS):
        logs[row["log_name"]].append(i)
    with ProcessPoolExecutor(max_workers=min(workers, len(logs)), initializer=begin,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        result = sorted((row for group in pool.map(one_log, logs.values()) for row in group), key=lambda row: row[0])
    if [row[0] for row in result] != list(range(len(tokens))):
        raise ValueError("Malformed development geometry coverage")
    passes, supported = np.stack([r[1] for r in result]), np.asarray([r[2] for r in result])
    # Independently replay the already issued strict TUNE-dev action for every beta.
    from credit_inertia import GRID, choose
    from credit_inertia_predict import BETA_NAMES
    for beta, tag in zip(GRID[1:], BETA_NAMES[1:], strict=True):
        with np.load(base / "predictions" / f"history-previous-vla-{tag}.npz", allow_pickle=False) as archived:
            reranked = [choose(score, row, beta) for score, row in zip(MENU["base"], passes, strict=True)]
            np.testing.assert_array_equal(MENU["ids"][np.arange(len(tokens)), reranked], archived["action_id"])
    write(base / "strict-ec", "TUNE-dev", MENU["ids"], passes, supported, tokens, PREVIOUS_TOKENS,
          PREVIOUS, folder / "menu.npz", source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.workers <= 40:
        parser.error("Use between 1 and 40 CPU workers")
    dev(args.workers)
