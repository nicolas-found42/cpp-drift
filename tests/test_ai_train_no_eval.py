"""Exercise training-only CLI output and C++ export metadata."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run(trainer, *args):
    result = subprocess.run([trainer, *args], text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise AssertionError(f"{args} returned {result.returncode}:\n{result.stdout}\n{result.stderr}")
    return result


def main(trainer, bench):
    with TemporaryDirectory(prefix="rx7drift-no-eval-") as scratch:
        folder = Path(scratch)
        export = folder / "no_eval.hpp"
        binary = folder / "no_eval.bin"
        for flags in (("--layouts", "0"), ("--layouts", "65"), ("--layouts", "2x"),
                      ("--layouts", "2", "--cpu"), ("--layouts", "2", "--classic-layout"),
                      ("--layouts", "4", "--envs", "2"), ("--sprint", "--no-eval"), ("--sprint", "--cpu"),
                      ("--sprint", "--eval-seconds", "0"), ("--ane-every", "4x"), ("--ane-every", "0"), ("--cpu", "--ane"),
                      ("--metal-only", "--ane"), ("--ane", "--envs", "512")):
            bad = subprocess.run([trainer, "--updates", "1", *flags], cwd=folder, capture_output=True)
            assert bad.returncode != 0, flags

        log = folder / "layout.jsonl"
        result = run(
            trainer,
            "--updates", "1", "--threads", "2", "--pretrain-skidpad", "0",
            "--seed", "2027", "--no-eval", "--log-jsonl", str(log), "--out-bin", str(binary),
        )
        floors = json.loads(log.read_text().splitlines()[0])["floors"]
        assert len(floors) == 7
        for floor in floors:
            assert 4 <= len(floor["links"]) <= 6
            assert all(len(wall) == 4 for wall in floor["links"])
        replay = run(bench, "--seed", "2027", "--weights", str(binary),
                     "--trace-json", "0", "--seconds", "0.1")
        replay_floors = json.loads(replay.stdout)["floors"]
        assert len(replay_floors) == len(floors)
        for actual, expected in zip(replay_floors, floors):
            assert len(actual["links"]) == len(expected["links"])
            for wall, source in zip(actual["links"], expected["links"]):
                assert all(abs(x - y) < 0.006 for x, y in zip(wall, source))
        report = run(bench, "--seed", "94001", "--weights", str(binary),
                     "--seconds", "0.1", "--csv", "--baseline")
        rows = list(csv.DictReader(report.stdout.splitlines()))
        assert len(rows) == 14 and all(None not in r and None not in r.values() for r in rows)
        for row in rows[:7]:
            assert 0 <= float(row["stationary_pct"]) <= 100
            assert int(row["recoveries"]) <= int(row["recovery_attempts"])
            assert int(row["banked_descents"]) <= int(row["banks"])
            assert row["completed_descent"] == "0"
        for flags in (("--weights", str(log)), ("--seed", "2027x")):
            assert subprocess.run([bench, *flags], capture_output=True).returncode != 0

        if "Metal 4 GPU active" in result.stdout:
            fast = run(trainer, "--efficient", "--updates", "2", "--no-eval", "--out-bin", str(binary))
            assert "envs=2048 | horizon=12 | epochs=1" in fast.stdout
            if "Core ML+Metal actor" in fast.stdout:
                assert "Core ML completed 3/12" in fast.stdout
                assert "Core ML actor vs CPU max absolute error" in fast.stdout
            else:
                assert "Using the Metal actor" in fast.stderr

            # Exercise automatic episode resets and the compacted timeout bootstrap
            # with more than one geometry and fewer than 512 timeouts per update.
            batch = run(trainer, "--efficient", "--layouts", "16", "--envs", "128",
                        "--ep-seconds", "0.2", "--updates", "2", "--seed", "2027",
                        "--no-eval", "--out-bin", str(binary), "--log-jsonl", str(log))
            assert "Training across 16 layouts, reporting on seed 2027" in batch.stdout
            batch_meta = json.loads(log.read_text().splitlines()[0])
            assert batch_meta["layouts"] == 16 and batch_meta["seed"] == 2027

            # A frozen actor makes checkpoint ties deterministic. The first ten
            # updates warm up the critic and do not consume the patience budget.
            sprint = run(trainer, "--sprint", "--updates", "40", "--eval-every", "2",
                         "--lr", "0", "--eval-seconds", "0.1", "--no-plr",
                         "--log-jsonl", str(log), "--out-bin", str(binary))
            assert "Completed 18/40 updates | best update 1 | skipped evaluations 0" in sprint.stdout
            records = [json.loads(line) for line in log.read_text().splitlines()]
            assert records[0]["sprint"]
            updates = [r for r in records if r["type"] == "update"]
            assert updates and all(abs(r["sps"] - 8 * r["decisions_s"]) <= 5 for r in updates)
            evals = [r for r in records if r["type"] == "eval"]
            assert [r["step"] for r in evals[:-1]] == [1, *range(2, 19, 2)]
            final = evals[-1]
            assert final["phase"] == "final" and final["stopped_early"]
            assert final["step"] == 18 and final["total"] == 40 and final["best_step"] == 1
            assert final["courses"] == evals[0]["courses"]
            assert final["validation"] == evals[0]["validation"]
            assert final["validation"]["starts"] == 21
            assert sum(r["continued"] for r in updates) > 0
            assert sum(r["escaped"] for r in updates) > 0
            assert binary.read_bytes() == Path(str(binary) + ".last").read_bytes()
            capped = run(trainer, "--sprint", "--updates", "3", "--init-bin", str(binary),
                         "--out-bin", str(folder / "capped.bin"), "--eval-seconds", "0.1",
                         "--threads", "1", "--log-jsonl", str(log))
            assert "Completed 3/3 updates" in capped.stdout
            assert not json.loads(log.read_text().splitlines()[-1])["stopped_early"]

        result = run(
            trainer,
            "--threads", "2",
            "--updates", "1",
            "--pretrain-skidpad", "0",
            "--no-eval",
            "--out-bin", str(binary),
            "--classic-layout", "--log-jsonl", str(log),
            "--out-cpp", str(export),
        )
        assert all(not f["links"] for f in json.loads(log.read_text().splitlines()[0])["floors"])
        output = result.stdout + result.stderr
        assert "Deterministic Headless Evaluation" not in output
        assert "B2F:" not in output
        assert "--no-eval disables eval-driven PLR updates" in result.stderr
        contents = export.read_text(encoding="utf8")
        assert "evaluation disabled by --no-eval" in contents
        assert "Tokyo B2F 60s:" not in contents
        assert "const PolicyWeights& pretrained_drift_policy()" in contents
        assert binary.stat().st_size > 0

        normal_export = folder / "normal.hpp"
        normal_binary = folder / "normal.bin"
        run(
            trainer,
            "--threads", "2",
            "--updates", "1",
            "--pretrain-skidpad", "0",
            "--eval-seconds", "1",
            "--out-bin", str(normal_binary),
            "--out-cpp", str(normal_export), "--log-jsonl", str(log),
        )
        normal = normal_export.read_text(encoding="utf8")
        assert "Tokyo B2F 60s:" in normal
        assert "evaluation disabled by --no-eval" not in normal
        records = [json.loads(line) for line in log.read_text().splitlines()]
        assert records[-1]["best_step"] == 1
        validation = records[-1]["validation"]
        assert validation["starts"] == 21
        assert 0 <= validation["stationary"] <= 1
        assert validation["recoveries"] <= validation["attempts"]
        assert len(set(records[0]["validation_seeds"])) == 3
        assert records[0]["seed"] not in records[0]["validation_seeds"]

        # A motionless actor cannot pass. Even a failed export must leave the
        # current bundled driver intact. Work entirely in the scratch directory.
        zero = folder / "stationary.bin"
        zero.write_bytes(bytes(binary.stat().st_size))
        rejected = subprocess.run([trainer, "--verify-descent", "--init-bin", str(zero)],
                                  text=True, capture_output=True)
        assert rejected.returncode == 2 and "0/3 complete" in rejected.stdout
        target = folder / "drift_ai_weights.cpp"
        target.write_text("original driver")
        failed = subprocess.run([trainer, "--cpu", "--updates", "1", "--envs", "4",
                                 "--horizon", "4", "--threads", "1", "--pretrain-skidpad", "0",
                                 "--lr", "0", "--eval-seconds", "0.1", "--init-bin", str(zero),
                                 "--out-cpp", str(target)], text=True, capture_output=True)
        assert failed.returncode != 0 and "failed descent test" in failed.stderr, failed
        assert target.read_text() == "original driver"
        zero.write_bytes(zero.read_bytes() + b"x")
        bad = subprocess.run([trainer, "--verify-descent", "--init-bin", str(zero)],
                             capture_output=True)
        assert bad.returncode == 1
        assert subprocess.run([trainer, "--verify-descent"], capture_output=True).returncode == 1


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
