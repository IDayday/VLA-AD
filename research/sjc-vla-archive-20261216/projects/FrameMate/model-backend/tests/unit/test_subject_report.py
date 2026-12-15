from training.subject.report import scored


def test_two_stops_on_incomplete_box_count_as_early_and_not_a_success():
    event = dict(
        view=[0, 0, 70, 70],
        after=[0, 0, 70, 70],
        http_status=200,
        elapsed_ms=40,
        signal="hold",
        visible=0.97,
        next_visible=0.97,
    )
    result = scored({"events": [event, event]})
    assert result["early_hold"] == 1 and result["success"] == 0


def test_gaining_area_then_cutting_the_subject_again_counts_both_actual_steps():
    views = [[0, 0, 50, 50], [5, 0, 55, 50], [0, 0, 50, 50]]
    events = [
        dict(
            view=views[i],
            after=views[min(i + 1, 2)],
            visible=frac,
            next_visible=nxt,
            signal=sig,
            http_status=200,
            elapsed_ms=30,
        )
        for i, (frac, nxt, sig) in enumerate(
            [(0.84, 1, "right"), (1, 0.84, "left"), (0.84, 0.84, "no_guidance")]
        )
    ]
    result = scored({"events": events})
    assert (result["steps"], result["improving"], result["worsening"]) == (2, 1, 1)
    assert result["ever_complete"] == result["recut"] == result["rejected"] == 1
    assert result["complete_end"] == result["success"] == 0
