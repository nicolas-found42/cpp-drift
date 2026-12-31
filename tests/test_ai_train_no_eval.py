"""Exercise training-only CLI output and C++ export metadata."""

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


def main(trainer):
    with TemporaryDirectory(prefix="rx7drift-no-eval-") as scratch:
        folder = Path(scratch)
        export = folder / "no_eval.hpp"
        binary = folder / "no_eval.bin"
        for flags in (("--ane-every", "4x"), ("--ane-every", "0"), ("--cpu", "--ane"),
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
        if "Metal 4 GPU active" in result.stdout:
            fast = run(trainer, "--efficient", "--updates", "2", "--no-eval", "--out-bin", str(binary))
            assert "envs=2048 | horizon=12 | epochs=1" in fast.stdout
            if "Core ML+Metal actor" in fast.stdout:
                assert "Core ML completed 3/12" in fast.stdout
                assert "Core ML actor vs CPU max absolute error" in fast.stdout
            else:
                assert "Using the Metal actor" in fast.stderr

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
            "--out-cpp", str(normal_export),
        )
        normal = normal_export.read_text(encoding="utf8")
        assert "Tokyo B2F 60s:" in normal
        assert "evaluation disabled by --no-eval" not in normal


if __name__ == "__main__":
    main(sys.argv[1])
