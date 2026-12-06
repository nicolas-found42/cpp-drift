#!/usr/bin/env python3
"""Score the handling suite and compare a candidate against frozen, paired cases."""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "1"
COLLECTIONS = ("canonical", "development", "holdout")
SIZES = {"canonical": 30, "development": 350, "holdout": 120}
# Fixtures are paired on actual inputs. Tuning overrides and measurements are deliberately excluded.
FIXTURE_KEYS = (
    "version", "id", "anchor", "variation", "split", "course", "title", "maneuver",
    "x_m", "y_m", "nominal_heading_deg", "heading_error_deg", "duration_s",
    "seed_speed_kmh", "pace_kmh", "parameter", "approach_scale", "steering_scale",
    "brake_scale", "response_delay_ticks", "arcade_assist", "differential",
)
CATEGORICAL_KEYS = {"version", "split", "course", "title", "maneuver", "differential"}
OPTIONAL = ("first_contact_s", "stop_time_s", "stop_distance_m", "recovery_time_s", "recovery_speed_kmh",
            "path_rms_m", "tuned_countersteer_assist", "tuned_steer_rate")
MEASUREMENTS = (
    "samples", "initial_speed_kmh", "peak_speed_kmh", "exit_speed_kmh", "peak_slip_deg", "exit_slip_deg",
    "peak_yaw_deg_s", "net_yaw_deg", "yaw_travel_deg", "distance_m", "progress_m", "contact_ticks", "spins",
    "left_course", "peak_impulse_ns", "min_clearance_m", "path_peak_m", "hold_drift_s", "second_drift_s",
    "links", "banked", "reverse_distance_m", "forward_after_reverse", "kick_rpm_rise",
    "surface_grip_span", "steer_saturation_s", "road_wheel_limit_s",
)
CONTINUOUS = {
    "clearance_m": ("min_clearance_m", -1),
    "path_rms_m": ("path_rms_m", 1),
    "stop_distance_m": ("stop_distance_m", 1),
    "recovery_time_s": ("recovery_time_s", 1),
    "steering_saturation_s": ("steer_saturation_s", 1),
}
HAZARDS = {"contact", "course-exit", "unexpected-spin", "incomplete-route", "no-stop", "no-reverse",
           "unsettled-recovery", "unlinked-drift", "hold-short", "full-lock-yaw-cap"}


def load(path):
    cases = {}
    with path.open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        fields = FIXTURE_KEYS + MEASUREMENTS + OPTIONAL
        header = reader.fieldnames or ()
        if missing := set(fields) - set(header):
            raise ValueError(f"{path} is missing fields {', '.join(sorted(missing))}")
        if len(header) != len(set(header)):
            raise ValueError(f"{path} has duplicate field names")
        for row in reader:
            identifier = int(row["id"])
            if not 1 <= identifier <= 500 or identifier in cases or row["version"] != VERSION:
                raise ValueError(f"{path} has a duplicate ID or unsupported fixture version at case {identifier}")
            if None in row or None in row.values() or row["split"] not in COLLECTIONS:
                raise ValueError(f"{path} has a malformed case {identifier}")
            values = {}
            for key in fields:
                value = row[key]
                if key in CATEGORICAL_KEYS:
                    values[key] = value
                    continue
                values[key] = None if value == "" and key in OPTIONAL else float(value)
                if values[key] is not None and not math.isfinite(values[key]):
                    raise ValueError(f"{path} case {identifier} has nonfinite {key}")
            if values["samples"] != round(values["duration_s"] * 240) + 1:
                raise ValueError(f"{path} case {identifier} does not contain a complete physics run")
            reasons, status = grade(values)
            cases[identifier] = {**values, "id": identifier, "status": status, "reasons": reasons}
    if not cases:
        raise ValueError(f"{path} contains no cases")
    return cases


def grade(case):
    """Predeclared diagnostics use maneuver-specific completion and independent hazards."""
    action = case["maneuver"]
    at_limit = action == "full-lock" and case["arcade_assist"] == 0.0
    reasons = []
    if case["contact_ticks"]:
        reasons.append("contact")
    if case["left_course"]:
        reasons.append("course-exit")
    if case["spins"] and not at_limit:
        reasons.append("unexpected-spin")

    peak = case["peak_slip_deg"]
    exit_speed = case["exit_speed_kmh"]
    turn = case["net_yaw_deg"] * case["parameter"]
    recovery = case["recovery_time_s"]
    if action == "launch":
        if case["peak_speed_kmh"] < case["parameter"] * 0.95 or abs(case["net_yaw_deg"]) > 4:
            reasons.append("launch-target-missed")
    elif action == "abs-stop":
        if case["stop_time_s"] is None or exit_speed > 1.1 or abs(case["net_yaw_deg"]) > 4:
            reasons.append("no-stop")
    elif action in {"lane-change", "slalom", "surface-grip"}:
        if case["progress_m"] < 0.70 * case["duration_s"] * case["pace_kmh"] / 3.6:
            reasons.append("incomplete-route")
        if case["path_rms_m"] is None or case["path_rms_m"] > 0.90:
            reasons.append("path-error")
        if peak > 22:
            reasons.append("too-much-slip")
        if action == "surface-grip" and case["surface_grip_span"] < 0.04:
            reasons.append("insufficient-grip-change")
    elif action in {"grip-turn", "brake-turn"}:
        if turn < (18 if action == "grip-turn" else 20):
            reasons.append("turn-angle-missed")
        if peak > 24:
            reasons.append("too-much-slip")
        if action == "brake-turn" and exit_speed > case["initial_speed_kmh"] * 0.86:
            reasons.append("insufficient-braking")
    elif action == "reverse":
        if not case["forward_after_reverse"] or case["reverse_distance_m"] < 1.0:
            reasons.append("no-reverse")
    elif action in {"handbrake", "clutch-kick"}:
        if peak < 14:
            reasons.append("no-drift-entry")
        if peak > 85:
            reasons.append("too-much-slip")
        if case["exit_slip_deg"] > 12 or exit_speed < 10:
            reasons.append("unsettled-recovery")
        if action == "clutch-kick" and case["kick_rpm_rise"] < 1000:
            reasons.append("clutch-rpm-rise-low")
    elif action == "power-drift":
        if case["hold_drift_s"] < 2.25:
            reasons.append("hold-short")
        if peak > 65:
            reasons.append("too-much-slip")
        if recovery is None or recovery > 1.5:
            reasons.append("unsettled-recovery")
    elif action == "full-lock":
        if at_limit:
            if not case["spins"]:
                reasons.append("limit-not-reproduced")
        else:
            if peak >= 90:
                reasons.append("assist-loss-of-control")
            if case["peak_yaw_deg_s"] > math.degrees(2.6) + 0.1:
                reasons.append("full-lock-yaw-cap")
    elif action == "linked-drift":
        if case["hold_drift_s"] < 0.20 or case["second_drift_s"] < 0.25 or not case["links"]:
            reasons.append("unlinked-drift")
        if peak > 85:
            reasons.append("too-much-slip")
        if exit_speed < 12:
            reasons.append("unsettled-recovery")
    elif action == "recovery":
        if recovery is None or recovery > 1.5:
            reasons.append("unsettled-recovery")
    else:
        raise ValueError(f"unknown maneuver {action} in case {case['id']}")
    return reasons, "review" if reasons else ("limit" if at_limit else "met")


def selection(cases, split):
    expected = {
        "all": set(COLLECTIONS),
        "tuning": {"canonical", "development"},
        "holdout": {"holdout"},
    }[split]
    rows = {identifier: c for identifier, c in cases.items() if c["split"] in expected}
    seen = Counter(c["split"] for c in rows.values())
    if seen != Counter({k: SIZES[k] for k in expected}):
        raise ValueError(f"{split} needs {', '.join(f'{SIZES[k]} {k}' for k in sorted(expected))}; got {dict(seen)}")
    return rows


def equal_fixtures(a, b):
    for key in FIXTURE_KEYS:
        if key in CATEGORICAL_KEYS:
            if a[key] != b[key]:
                return False
        elif not math.isclose(a[key], b[key], rel_tol=0, abs_tol=1e-7):
            return False
    return True


def summarize(cases):
    statuses = Counter(c["status"] for c in cases.values())
    reasons = Counter(reason for c in cases.values() for reason in c["reasons"])
    groups = defaultdict(Counter)
    for c in cases.values():
        for key in ("course", "maneuver", "split"):
            groups[f"{key}/{c[key]}"][c["status"]] += 1
    return {
        "counts": dict(statuses), "reasons": dict(reasons),
        "groups": {name: dict(counter) for name, counter in sorted(groups.items())},
        "physics_samples": sum(int(c["samples"]) for c in cases.values()),
    }


def continuous_stats(rows):
    if not rows:
        return {"pairs": 0}
    values = sorted(value for _, value in rows)
    return {
        "pairs": len(rows), "median_delta": statistics.median(values),
        "p90_delta": values[math.ceil(len(values) * 0.9) - 1],
        "worst_case": max(rows, key=lambda r: r[1])[0], "worst_delta": values[-1],
    }


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys():
        raise ValueError("candidate and baseline case IDs differ")
    rows = []
    values = defaultdict(list)
    by_group = defaultdict(Counter)
    for identifier, a in sorted(baseline.items()):
        b = candidate[identifier]
        if not equal_fixtures(a, b):
            raise ValueError(f"case {identifier} uses a different fixture; create a new benchmark version")
        new_reasons = set(b["reasons"]) - set(a["reasons"])
        new_hazards = sorted(new_reasons & HAZARDS)
        if a["status"] != "review" and b["status"] == "review":
            classification = "regressed"
        elif a["status"] == "review" and b["status"] != "review" and not new_hazards:
            classification = "improved"
        elif new_hazards:
            classification = "new-hazard"
        else:
            classification = "unchanged"
        d = {
            "id": identifier, "anchor": int(a["anchor"]), "split": a["split"], "course": a["course"],
            "maneuver": a["maneuver"], "baseline": a["status"], "candidate": b["status"],
            "outcome": classification, "new_hazards": new_hazards,
            "baseline_reasons": a["reasons"], "candidate_reasons": b["reasons"],
        }
        for key, (metric, sign) in CONTINUOUS.items():
            delta = None
            # Failure is an outcome. A stalled car's clearance or RMS is not a better run.
            if a["status"] == b["status"] == "met" and a[metric] is not None and b[metric] is not None:
                delta = sign * (b[metric] - a[metric])
                values[key].append((identifier, delta))
            d[f"worse_delta_{key}"] = delta
        for key in ("course", "maneuver", "split"):
            by_group[f"{key}/{a[key]}"][classification] += 1
        rows.append(d)
    return rows, {
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "new_hazard_cases": [r["id"] for r in rows if r["new_hazards"]],
        "groups": {key: dict(val) for key, val in sorted(by_group.items())},
        "continuous": {key: continuous_stats(values[key]) for key in CONTINUOUS},
    }


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "|".join(value) if isinstance(value, list) else value
                             for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    report = subs.add_parser("report", help="score a full benchmark or one of its two run splits")
    report.add_argument("benchmark", type=Path)
    paired = subs.add_parser("compare", help="pair candidate and baseline by stable case ID")
    paired.add_argument("baseline", type=Path)
    paired.add_argument("candidate", type=Path)
    paired.add_argument("--gate", action="store_true", help="exit 1 when any new hard failure or status regression appears")
    for sub in (report, paired):
        sub.add_argument("--split", choices=("all", "tuning", "holdout"), default="all")
        sub.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()

    try:
        if options.command == "report":
            cases = selection(load(options.benchmark), options.split)
            result = summarize(cases)
            options.out.mkdir(parents=True, exist_ok=True)
            save_csv(options.out / "scored.csv", [cases[identifier] for identifier in sorted(cases)])
            save_json(options.out / "report.json", result)
            print(f"{len(cases)} scenarios: {result['counts']}; {result['physics_samples']:,} observations")
            return 0
        baseline = selection(load(options.baseline), options.split)
        candidate = selection(load(options.candidate), options.split)
        delta_rows, result = compare(baseline, candidate)
        options.out.mkdir(parents=True, exist_ok=True)
        save_csv(options.out / "paired.csv", delta_rows)
        save_json(options.out / "comparison.json", result)
        print(f"{len(delta_rows)} matched cases: {result['outcomes']}")
        print(f"New hard-failure cases: {result['new_hazard_cases']}")
        if options.gate and (result["new_hazard_cases"] or result["outcomes"].get("regressed")):
            return 1
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"handling-feedback: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
