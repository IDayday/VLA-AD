from training.subject.world import COMPLETE, make_starts, move, visible


def test_steps_restore_clipped_edges_and_keep_full_subject():
    size = (840, 680)
    box = (300, 230, 500, 420)
    for seed in range(24):
        _, poses = make_starts(size, box, seed)
        assert len(poses) == 3
        assert visible(box, poses["full"]) == 1
        for direction, v in poses.items():
            if direction == "full":
                assert move(size, v, "hold") == v
                continue
            assert 0.75 <= visible(box, v) <= 0.81
            for _ in range(3):
                before = visible(box, v)
                v = move(size, v, direction)
                assert visible(box, v) >= before
                if visible(box, v) >= COMPLETE:
                    break
            assert visible(box, v) >= COMPLETE


def test_subject_can_remain_complete_away_from_center():
    box = (35, 28, 55, 42)
    for view in ((5, 2, 75, 56), (10, 10, 80, 64)):
        assert visible(box, view) == 1
    assert move((100, 100), (0, 0, 70, 54), "left") == (0, 0, 70, 54)


def test_every_frozen_start_has_a_visible_recoverable_subject():
    from training.subject.world import manifest, pixel_box, starts

    authors = set()
    for split in ("train", "dev", "blind"):
        rows = manifest(split)
        keys = {r["author_id"] for r in rows}
        assert keys.isdisjoint(authors)
        authors.update(keys)
        for row in rows:
            box = pixel_box(row)
            _, poses = starts(row)
            assert len(poses) == 3
            for key, view in poses.items():
                if key == "full":
                    assert visible(box, view) >= 0.999
                    continue
                assert 0.75 <= visible(box, view) <= 0.81
                for _ in range(3):
                    new = move(row["size"], view, key)
                    assert visible(box, new) > visible(box, view)
                    view = new
                    if visible(box, view) >= COMPLETE:
                        break
                assert visible(box, view) >= COMPLETE
