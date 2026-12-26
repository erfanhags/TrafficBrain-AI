"""One-to-one crossing evaluation for a single video."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_events(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"frame", "class_name", "direction"} <= set(rows.fieldnames or []):
            raise ValueError(f"{path}: expected frame,class_name,direction")
        for row in rows:
            name = (row["class_name"] or "").strip().lower()
            direction = row["direction"]
            frame = int(row["frame"] or "")
            if (frame < 1 or direction not in ("A_to_B", "B_to_A")
                    or name not in ("car", "truck", "bus", "motorcycle")):
                raise ValueError(f"{path}:{rows.line_num}: invalid crossing")
            groups[name, direction].append(frame)
    return groups


def matches(actual, predicted, tolerance):
    # Earliest compatible pair maximizes cardinality for a fixed time window.
    i = j = hits = 0
    a, p = sorted(actual), sorted(predicted)
    while i < len(a) and j < len(p):
        if p[j] < a[i] - tolerance:
            j += 1
        elif a[i] < p[j] - tolerance:
            i += 1
        else:
            hits += 1
            i += 1
            j += 1
    return hits


def metrics(n, m, hits):
    return dict(actual=n, predicted=m, tp=hits, fp=m-hits, fn=n-hits,
                absolute_count_error=abs(n-m),
                precision=hits/m if m else None, recall=hits/n if n else None,
                f1=2*hits/(n+m) if n+m else None)


def evaluate(truth, predicted, tolerance):
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative")
    breakdown = {}
    for key in sorted(truth.keys() | predicted.keys()):
        a, p = truth.get(key, []), predicted.get(key, [])
        breakdown["/".join(key)] = metrics(len(a), len(p), matches(a, p, tolerance))
    totals = [sum(row[k] for row in breakdown.values()) for k in ("actual", "predicted", "tp")]
    return dict(tolerance_frames=tolerance, overall=metrics(*totals), groups=breakdown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--tolerance", type=int, default=5)
    args = parser.parse_args()
    try:
        report = evaluate(read_events(args.truth), read_events(args.predictions), args.tolerance)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
