#!/usr/bin/env python3
"""Validate the actual files and results from rx7drift --smoke-test."""

import re
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    directory = Path(sys.argv[1])
    log = (directory / "window-smoke.log").read_text()
    captures = re.findall(
        r"^(\d\d-[a-z-]+\.ppm) logical=(\d+)x(\d+) drawable=(\d+)x(\d+) level=(.+)$",
        log, re.M,
    )
    expected = [
        ("01-wide.ppm", 1280, 720, "B2 GARAGE"),
        ("02-narrow.ppm", 420, 760, "B2 GARAGE"),
        ("03-resized.ppm", 960, 540, "B2 GARAGE"),
        ("04-roof-reset.ppm", 960, 540, "ROOF DECK"),
        ("05-roof-driving.ppm", 1280, 800, "ROOF DECK"),
    ]
    require(len(captures) == len(expected), "Wrong number of window capture records")
    for (name, lw, lh, dw, dh, level), (shot, width, height, course) in zip(captures, expected):
        require((name, int(lw), int(lh), level) == (shot, width, height, course),
                f"Wrong window dimensions or course for {name}")
        w, h = int(dw), int(dh)
        require(w >= width and h >= height, f"Wrong drawable size for {name}")
        ppm = (directory / name).read_bytes()
        header = f"P6\n{w} {h}\n255\n".encode()
        require(ppm.startswith(header) and len(ppm) == len(header) + 3 * w * h,
                f"Invalid PPM dimensions or payload for {name}")
        require(len(set(ppm[len(header)::123])) >= 16, f"Blank or flat frame for {name}")
        print(f"{name}: {lw}x{lh} window, {w}x{h} drawable, {course}")
    courses = re.findall(r"^Course key verified: (.+)$", log, re.M)
    require(courses == ["ROOF DECK", "B2 PRACTICE", "GYMKHANA", "FIGURE EIGHT", "P2 NIGHT SHIFT",
                        "P3 SLALOM", "B2 GARAGE"], "The live course key did not visit every course in order")
    print("Course key verified in order: " + " / ".join(courses))
    impact = re.search(r"^Impact steps: (\d+)$", log, re.M)
    require(impact and int(impact[1]) > 0 and "GPU errors: 0\n" in log
            and "Window smoke completed." in log, "No valid collision or successful GPU completion")
    print(f"Window smoke verified with {impact[1]} impact steps and zero GPU errors.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify-captures.py <window-smoke-directory>")
    main()
