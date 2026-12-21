"""Score human-verified crossing labels against a processor/API event JSON."""

from __future__ import annotations

import argparse
import csv
import json
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Any


def load_labels(path: Path, *, zero_events_confirmed: bool = False) -> list[dict[str, Any]]:
    labels: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row_number, row in enumerate(csv.DictReader(stream), start=2):
            verified = (row.get("candidate_verified_completed_crossing") or "").strip().lower()
            if not verified:
                if any((value or "").strip() for value in row.values()):
                    raise ValueError(f"label row {row_number} is incomplete or unverified")
                continue
            if verified in {"zero", "zero_events", "no_events"}:
                if any((row.get(key) or "").strip() for key in ("approx_source_timestamp_s", "direction_IN_or_OUT")):
                    raise ValueError(f"zero-event confirmation on row {row_number} must not contain an event")
                zero_events_confirmed = True
                continue
            if verified not in {"yes", "true", "1", "verified"}:
                raise ValueError(f"label row {row_number} is not candidate-verified")
            direction = (row.get("direction_IN_or_OUT") or "").strip().upper()
            timestamp = float(row["approx_source_timestamp_s"])
            if direction not in {"IN", "OUT"} or not isfinite(timestamp) or timestamp < 0:
                raise ValueError(f"label row {row_number} has invalid direction or timestamp")
            labels.append({"direction": direction, "time": timestamp})
    if zero_events_confirmed and labels:
        raise ValueError("zero-event confirmation conflicts with event labels")
    if not labels and not zero_events_confirmed:
        raise ValueError("no candidate-verified labels; explicitly confirm zero events in the CSV")
    return labels


def load_predictions(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    events = payload.get("events")
    if not isinstance(events, list):
        raise ValueError("prediction JSON must contain an events array")
    predictions = []
    for index, event in enumerate(events):
        direction = str(event.get("direction", "")).upper()
        if "time_ms" in event:
            timestamp = float(event["time_ms"]) / 1000
        elif "timestamp_seconds" in event:
            timestamp = float(event["timestamp_seconds"])
        else:
            raise ValueError(f"prediction event {index} has no supported timestamp")
        if direction not in {"IN", "OUT"} or not isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"prediction event {index} has invalid direction or timestamp")
        predictions.append({"direction": direction, "time": timestamp})
    return predictions


def _match_by_time(
    labels: list[dict[str, Any]], predictions: list[dict[str, Any]], tolerance: float
) -> tuple[tuple[int, int], ...]:
    """Maximum-cardinality, minimum-time-error, order-preserving event match."""
    labels = sorted(labels, key=lambda event: event["time"])
    predictions = sorted(predictions, key=lambda event: event["time"])

    @lru_cache(maxsize=None)
    def solve(i: int, j: int) -> tuple[int, float, tuple[tuple[int, int], ...]]:
        if i == len(labels) or j == len(predictions):
            return 0, 0.0, ()
        options = [solve(i + 1, j), solve(i, j + 1)]
        delta = abs(labels[i]["time"] - predictions[j]["time"])
        if delta <= tolerance:
            count, cost, pairs = solve(i + 1, j + 1)
            options.append((count + 1, cost + delta, ((i, j),) + pairs))
        return min(options, key=lambda result: (-result[0], result[1], result[2]))

    _, _, local_pairs = solve(0, 0)
    # Return indices into the sorted arrays; callers use the same sorted order.
    return local_pairs


def score_events(
    labels: list[dict[str, Any]], predictions: list[dict[str, Any]], tolerance_seconds: float = 1.0
) -> dict[str, Any]:
    if not isfinite(tolerance_seconds) or tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    labels = sorted(labels, key=lambda event: (event["time"], event["direction"]))
    predictions = sorted(predictions, key=lambda event: (event["time"], event["direction"]))
    label_used: set[int] = set()
    prediction_used: set[int] = set()
    true_positive = 0
    for direction in ("IN", "OUT"):
        label_indices = [i for i, event in enumerate(labels) if event["direction"] == direction]
        prediction_indices = [i for i, event in enumerate(predictions) if event["direction"] == direction]
        pairs = _match_by_time(
            [labels[i] for i in label_indices], [predictions[i] for i in prediction_indices], tolerance_seconds
        )
        for li, pi in pairs:
            label_used.add(label_indices[li])
            prediction_used.add(prediction_indices[pi])
            true_positive += 1

    duplicates = 0
    for pi, prediction in enumerate(predictions):
        if pi in prediction_used:
            continue
        if any(
            label["direction"] == prediction["direction"]
            and abs(label["time"] - prediction["time"]) <= tolerance_seconds
            for label in labels
        ):
            prediction_used.add(pi)
            duplicates += 1

    remaining_label_indices = [i for i in range(len(labels)) if i not in label_used]
    remaining_prediction_indices = [i for i in range(len(predictions)) if i not in prediction_used]
    wrong_direction = 0
    for direction in ("IN", "OUT"):
        opposite = "OUT" if direction == "IN" else "IN"
        label_indices = [i for i in remaining_label_indices if labels[i]["direction"] == direction]
        prediction_indices = [i for i in remaining_prediction_indices if predictions[i]["direction"] == opposite]
        pairs = _match_by_time(
            [labels[i] for i in label_indices], [predictions[i] for i in prediction_indices], tolerance_seconds
        )
        for li, pi in pairs:
            label_used.add(label_indices[li])
            prediction_used.add(prediction_indices[pi])
            wrong_direction += 1

    misses = sum(i not in label_used for i in range(len(labels)))
    other_false_positives = sum(i not in prediction_used for i in range(len(predictions)))
    false_positives = duplicates + wrong_direction + other_false_positives
    false_negatives = misses + wrong_direction
    precision = true_positive / (true_positive + false_positives) if true_positive + false_positives else None
    recall = true_positive / (true_positive + false_negatives) if true_positive + false_negatives else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        "tolerance_seconds": tolerance_seconds,
        "ground_truth": {direction.lower(): sum(e["direction"] == direction for e in labels) for direction in ("IN", "OUT")},
        "predicted": {direction.lower(): sum(e["direction"] == direction for e in predictions) for direction in ("IN", "OUT")},
        "true_positive": true_positive,
        "misses": misses,
        "duplicates": duplicates,
        "wrong_direction": wrong_direction,
        "other_false_positives": other_false_positives,
        "false_positive_total": false_positives,
        "false_negative_total": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="candidate-verified event CSV")
    parser.add_argument("--predictions", required=True, type=Path, help="processor/API result JSON")
    parser.add_argument("--tolerance", type=float, default=1.0, help="timestamp matching tolerance in seconds")
    args = parser.parse_args()
    print(json.dumps(score_events(load_labels(args.labels), load_predictions(args.predictions), args.tolerance), indent=2))


if __name__ == "__main__":
    main()
