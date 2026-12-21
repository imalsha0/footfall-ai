from pathlib import Path

import pytest

from scripts.score_events import load_labels, score_events


def event(direction: str, time: float) -> dict[str, object]:
    return {"direction": direction, "time": time}


def test_score_counts_correct_missed_duplicate_wrong_direction_and_other_fp():
    result = score_events(
        [event("IN", 1), event("OUT", 4), event("IN", 8)],
        [event("IN", 1.2), event("IN", 1.4), event("IN", 4.1), event("OUT", 8.1), event("OUT", 12)],
        tolerance_seconds=0.5,
    )
    assert result["ground_truth"] == {"in": 2, "out": 1}
    assert result["predicted"] == {"in": 3, "out": 2}
    assert result["true_positive"] == 1
    assert result["duplicates"] == 1
    assert result["wrong_direction"] == 2
    assert result["other_false_positives"] == 1
    assert result["misses"] == 0
    assert result["precision"] == 0.2
    assert result["recall"] == 1 / 3


def test_score_supports_backward_or_duplicate_timestamps_deterministically():
    labels = [event("IN", 2), event("IN", 2)]
    predictions = [event("IN", 2), event("IN", 2)]
    result = score_events(labels, predictions, tolerance_seconds=0)
    assert result["true_positive"] == 2
    assert result["precision"] == 1
    assert result["recall"] == 1
    assert result["f1"] == 1


def test_empty_denominators_are_reported_as_unavailable():
    result = score_events([], [], tolerance_seconds=1)
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None


def test_label_loader_rejects_incomplete_rows_and_unconfirmed_empty_file():
    test_root = Path(__file__).with_name(".test-work")
    test_root.mkdir(exist_ok=True)
    path = test_root / "score-labels.csv"
    path.write_text(
        "event_no,approx_source_timestamp_s,direction_IN_or_OUT,candidate_verified_completed_crossing,notes_or_ambiguity\n"
        "1,2.0,IN,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete or unverified"):
        load_labels(path)
    path.write_text(
        "event_no,approx_source_timestamp_s,direction_IN_or_OUT,candidate_verified_completed_crossing,notes_or_ambiguity\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="explicitly confirm zero events"):
        load_labels(path)


def test_label_loader_requires_explicit_candidate_confirmed_zero():
    test_root = Path(__file__).with_name(".test-work")
    test_root.mkdir(exist_ok=True)
    path = test_root / "score-zero-labels.csv"
    path.write_text(
        "event_no,approx_source_timestamp_s,direction_IN_or_OUT,candidate_verified_completed_crossing,notes_or_ambiguity\n"
        "0,,,zero,\n",
        encoding="utf-8",
    )
    assert load_labels(path) == []
