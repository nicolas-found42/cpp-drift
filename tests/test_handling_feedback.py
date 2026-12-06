"""Exercise the entry points around a frozen handling reference."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT / "scripts/handling-feedback.py"
REFERENCE = ROOT / "tools/handling_baseline_v1.csv"


def run(args, expected_code=0):
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    if result.returncode != expected_code:
        raise AssertionError(f"{args} returned {result.returncode}:\n{result.stdout}\n{result.stderr}")
    return result


def save(path, fields, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(bench):
    with REFERENCE.open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames

    with TemporaryDirectory(prefix="rx7drift-handling-") as scratch:
        folder = Path(scratch)
        candidate = folder / "candidate.csv"
        report = folder / "pair"
        gate = [sys.executable, SCORE, "compare", REFERENCE, candidate, "--out", report, "--gate"]

        save(candidate, fields, reversed(rows))
        run(gate)
        result = json.loads((report / "comparison.json").read_text(encoding="utf8"))
        assert result["outcomes"] == {"unchanged": 500}

        # Case 7 already requires review for path error. New contact must fail the gate.
        case = rows[6]
        assert case["id"] == "7" and case["contact_ticks"] == "0"
        case.update(contact_ticks="1", first_contact_s="2.0")
        save(candidate, fields, rows)
        run(gate, expected_code=1)
        result = json.loads((report / "comparison.json").read_text(encoding="utf8"))
        assert result["new_hazard_cases"] == [7]
        assert result["outcomes"] == {"unchanged": 499, "new-hazard": 1}

        rows[0]["parameter"] = "999"
        save(candidate, fields, rows)
        assert "different fixture" in run(gate, expected_code=2).stderr
        save(candidate, fields, rows[:-1])
        assert "120 holdout" in run(gate, expected_code=2).stderr

        destination = folder / "run"
        marker = destination / ".handling-in-progress"
        marker.mkdir(parents=True)
        args = [bench, "--out", destination, "--split", "holdout"]
        assert "reserved" in run(args, expected_code=1).stderr
        assert not (destination / "summary.partial.csv").exists()
        marker.rmdir()

        run(args)
        assert not marker.exists()
        summary = destination / "summary.csv"
        first_run = summary.read_bytes()
        run([sys.executable, SCORE, "compare", REFERENCE, summary, "--split", "holdout",
             "--out", report, "--gate"])
        assert "preserve previous results" in run(args, expected_code=1).stderr
        assert summary.read_bytes() == first_run


if __name__ == "__main__":
    main(sys.argv[1])
