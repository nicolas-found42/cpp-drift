"""Exercise training-only CLI output and C++ export metadata."""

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
        result = run(
            trainer,
            "--threads", "2",
            "--updates", "1",
            "--pretrain-skidpad", "0",
            "--no-eval",
            "--out-bin", str(binary),
            "--out-cpp", str(export),
        )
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
